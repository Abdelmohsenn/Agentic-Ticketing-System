"""
scripts/evaluate_rag.py

Runs the RAG pipeline (retrieval gate -> retrieval -> query rewrite -> agent
answer) over the persisted question bank in data/eval_questions.json, and
scores completed answers with ragas. The judge model is RAGAS_LLM_MODEL
(see .env) served by Ollama Cloud (https://ollama.com) -- set
OLLAMA_CLOUD_API_KEY in .env before running.

data/eval_questions.json (100 items: 33 from kb_9month.json, 67 synthesized
from Tracks_Merged-V2.json across all 32 tracks) is a checkpoint file: each
item has a "status" of "not done" or "done". The agent's answer
model runs on Groq, which caps free-tier usage well below 100 requests, so
`--mode answer` only processes a small batch of "not done" items per run and
saves progress after every single item (to data/eval_answers.json and back
into data/eval_questions.json) -- re-running the command later picks up
exactly where the last run left off, even if it was interrupted by a
rate-limit error partway through a batch.

Once enough items are marked "done", `--mode score` runs ragas over the
accumulated answers and writes the per-question CSV.

Usage:
    uv run --group eval python scripts/evaluate_rag.py --mode answer --batch-size 13 --delay 15
    uv run --group eval python scripts/evaluate_rag.py --mode score
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

# The ground truth is Arabic; Windows' default console codepage (cp1252) can't
# print it, so force UTF-8 stdout before anything else writes to it.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from datasets import Dataset
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)
from ragas.run_config import RunConfig

from app.agent.agent import build_agent
from app.agent.llm import get_llm
from app.agent.prompts.rag_gate import RAG_GATE_PROMPT
from app.agent.query_rewrite import rewrite_query
from app.core.config import get_settings
from app.core.container import get_container, get_session
from app.rag.embeddings.provider import get_embedding_provider
from app.rag.retrieval.pgvector import PgVectorRetriever

# Ollama Cloud can't keep up with ragas' default 16 concurrent judge calls per
# row (answer_relevancy alone issues 3 LLM calls/row on top of the other
# metrics) -- that flood is what causes the intermittent "too many requests"
# / timeout errors that silently blank out a metric instead of failing loudly.
# Serializing to a couple of workers with a longer timeout and more retries
# trades speed for actually getting a score back for every row.
JUDGE_RUN_CONFIG = RunConfig(timeout=300, max_retries=8, max_wait=90, max_workers=2)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
QUESTIONS_FILE = DATA_DIR / "eval_questions.json"
ANSWERS_FILE = DATA_DIR / "eval_answers.json"


class RagPipeline:
    """Reproduces ITI_Assistant.answer() (see src/app/assistant.py), but also
    returns the retrieved chunks so ragas can score retrieval and generation
    separately. Each call is treated as a fresh, single-turn conversation --
    no history is threaded between questions in the eval set.
    """

    def __init__(self):
        self.settings = get_settings()
        self._agent = build_agent()
        self._rag_gate_llm = get_llm(self.settings.rag_gate_model_name or self.settings.llm_model)

    def needs_retrieval(self, question: str) -> bool:
        prompt = RAG_GATE_PROMPT.format(message=question)
        response = self._rag_gate_llm.invoke([("user", prompt)])
        return response.content.strip().upper().startswith("Y")

    async def retrieve(self, question: str) -> list[str]:
        query_vec = await get_embedding_provider().embed_query(question)

        async for session in get_session():
            results = await PgVectorRetriever(session).search(query_vec, top_k=self.settings.top_k)

        return [f"[{r.metadata.get('title')}] {r.content}" for r in results]

    async def answer(self, question: str, thread_id: str) -> tuple[str, list[str]]:
        contexts: list[str] = []
        search_query = question
        if self.needs_retrieval(question):
            search_query = rewrite_query(question, [])
            contexts = await self.retrieve(search_query)

        content = question if not contexts else f"Context:\n{chr(10).join(contexts)}\n\nQuestion:\n{question}"

        response = await self._agent.ainvoke(
            {"messages": [{"role": "user", "content": content}]},
            config={"configurable": {"thread_id": thread_id}},
        )
        return response["messages"][-1].content, contexts


def load_questions() -> list[dict]:
    """data/eval_questions.json: the persisted 100-item question bank (see
    scripts/generate_eval_questions.py). Each item tracks its own "status":
    "not done" until the agent has answered it, then "done".
    """
    if not QUESTIONS_FILE.exists():
        raise SystemExit(
            f"{QUESTIONS_FILE} not found. Run scripts/generate_eval_questions.py first."
        )
    return json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))


def save_questions(items: list[dict]) -> None:
    QUESTIONS_FILE.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")


def load_answers() -> dict:
    if not ANSWERS_FILE.exists():
        return {}
    return json.loads(ANSWERS_FILE.read_text(encoding="utf-8"))


def save_answers(answers: dict) -> None:
    ANSWERS_FILE.write_text(json.dumps(answers, ensure_ascii=False, indent=2), encoding="utf-8")


async def run_answer_batch(batch_size: int, delay: float) -> None:
    """Answers up to `batch_size` "not done" questions with the Groq-backed
    agent, saving progress to disk after every single item -- so a Groq
    rate-limit error partway through a batch only loses the in-flight item,
    and the next run resumes from there. Sleeps `delay` seconds between
    requests to avoid tripping Groq's rate limit / request timeouts.

    A question whose call raises (rate limit, timeout, etc.) is counted as
    failed and left "not done" so it's retried on the next run, rather than
    aborting the rest of the batch.
    """
    all_items = load_questions()
    pending = [i for i in all_items if i["status"] != "done"]
    if not pending:
        print("All questions are already marked done. Run --mode score to evaluate.")
        return

    batch = pending[:batch_size]
    print(f"Answering {len(batch)} question(s) ({len(pending)} remaining before this run)...")

    answers = load_answers()
    failed = 0
    pipeline = RagPipeline()
    try:
        for i, item in enumerate(batch, start=1):
            print(f"[{i}/{len(batch)}] {item['question']}")

            try:
                answer, contexts = await pipeline.answer(item["question"], thread_id=f"eval-{item['id']}")
            except Exception as exc:
                failed += 1
                print(f"  FAILED ({exc.__class__.__name__}: {exc}) -- left as not done, will retry later.")
            else:
                answers[item["id"]] = {
                    "question": item["question"],
                    "response": answer,
                    "retrieved_contexts": contexts or [""],
                    "reference": item["reference"],
                }
                save_answers(answers)

                item["status"] = "done"
                save_questions(all_items)

            if i < len(batch):
                await asyncio.sleep(delay)
    finally:
        await get_container().dispose()

    done_count = sum(1 for i in all_items if i["status"] == "done")
    print(f"\nDone. {done_count}/{len(all_items)} questions answered overall. {failed} failed this run.")


def build_judge_llm() -> LangchainLLMWrapper:
    """Judge model for ragas metrics: RAGAS_LLM_MODEL on Ollama Cloud.

    Ollama Cloud is the same Ollama API, just hosted -- point base_url at
    https://ollama.com and authenticate with a bearer token instead of
    running the model locally.
    """
    settings = get_settings()

    # These three carry no default in config.py, so .env is the only place they
    # can come from. Only this script reads them, which is why the app does not
    # demand them at startup and the check lives here instead.
    missing = [
        name
        for name, value in (
            ("RAGAS_LLM_MODEL", settings.ragas_llm_model),
            ("OLLAMA_CLOUD_BASE_URL", settings.ollama_cloud_base_url),
            ("OLLAMA_CLOUD_API_KEY", settings.ollama_cloud_api_key),
        )
        if not value
    ]
    if missing:
        raise SystemExit(
            "Uncomment the ragas block in .env and fill in: "
            + ", ".join(missing)
            + "\nGet an API key at https://ollama.com/settings/keys."
        )

    chat = ChatOllama(
        model=settings.ragas_llm_model,
        base_url=settings.ollama_cloud_base_url,
        client_kwargs={"headers": {"Authorization": f"Bearer {settings.ollama_cloud_api_key}"}},
    )
    return LangchainLLMWrapper(chat)


def build_judge_embeddings() -> LangchainEmbeddingsWrapper:
    """Embeddings for ragas metrics that need semantic similarity
    (answer_relevancy, context_precision). Reuses the same model the app
    embeds the knowledge base with, so scores stay comparable.
    """
    settings = get_settings()
    return LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name=settings.embedding_model))


def run_score(output: Path) -> None:
    """Scores every answered ("done") question with ragas. Doesn't touch Groq
    at all -- only the Ollama Cloud judge -- so it isn't limited by batch size.
    """
    answers = load_answers()
    if not answers:
        raise SystemExit(f"No answers found in {ANSWERS_FILE}. Run --mode answer first.")

    rows = [
        {
            "user_input": a["question"],
            "response": a["response"],
            "retrieved_contexts": a["retrieved_contexts"],
            "reference": a["reference"],
        }
        for a in answers.values()
    ]
    dataset = Dataset.from_list(rows)

    settings = get_settings()
    # Built first so a missing RAGAS_ / OLLAMA_CLOUD_ value stops the run here,
    # rather than after a line claiming it is scoring with a judge of None.
    judge = build_judge_llm()

    print(f"Scoring {len(rows)} answered question(s) with ragas (judge: {settings.ragas_llm_model} via Ollama Cloud)...")
    result = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=judge,
        embeddings=build_judge_embeddings(),
        run_config=JUDGE_RUN_CONFIG,
    )

    result.to_pandas().to_csv(output, index=False)

    print("\n" + "=" * 60)
    print("Ragas evaluation results (averages)")
    print("=" * 60)
    print(result)
    print(f"\nPer-question scores written to {output}")


async def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline with ragas.")
    parser.add_argument(
        "--mode",
        choices=["answer", "score"],
        default="answer",
        help="'answer': run the Groq-backed agent over a batch of not-done questions. "
        "'score': run ragas over every answered question so far. Default: answer.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=13, help="Max questions to answer in this run (answer mode only). Default: 13."
    )
    parser.add_argument(
        "--delay", type=float, default=15.0, help="Seconds to wait between questions (answer mode only). Default: 15."
    )
    parser.add_argument(
        "--output", type=Path, default=Path("eval_results.csv"), help="Where to write per-question scores (score mode only)."
    )
    args = parser.parse_args()

    if args.mode == "answer":
        await run_answer_batch(args.batch_size, args.delay)
    else:
        run_score(args.output)


if __name__ == "__main__":
    asyncio.run(main())
