"""schema overhaul: zoho owns tickets, add inquiries and user_summaries

Revision ID: 5e82cf5ec9e3
Revises: a7c31f9d2b04
Create Date: 2026-08-18 05:20:08.287343

Four tables go, two arrive, and the two OTP tables get new primary keys.

DROPPED
  tickets          Zoho Desk owns tickets outright now. They are read back over
                   its API, so a local mirror is a second source of truth that
                   can only ever be wrong.
  chats, messages, chat_summaries
                   Conversation state was never wired up. The agent keeps its
                   own history in memory and nothing ever read these.

  Dropping `tickets` also removes the last write path into `users`. That table
  stands in for ITI's own, which we do not own, so it is read-only to us now.

ADDED
  inquiries        Every Q&A the bot handles, so IT support can review how well
                   retrieval is doing. Flat on purpose: no user link, because
                   most people asking a question are never identified.
  user_summaries   One rolling summary per known user. Shared primary key with
                   `users`, so one row per user holds by construction.

--------------------------------------------------------------------------
HAND-EDITED after --autogenerate. Three things it got wrong:
--------------------------------------------------------------------------
1. It emitted `alter_column` from INTEGER to UUID for both OTP primary keys.
   Postgres has no cast between those two types, so that statement fails
   outright. Both tables are dropped and recreated below instead. Their rows
   live for minutes -- a code expires in five, a verification in tens -- so
   there is nothing worth preserving, and a real in-place swap would mean
   dropping the sequence, adding a column, backfilling, then rebuilding the
   foreign key and every index.

2. `alter_column` carries no server_default, so the new keys would have had
   none and every insert would fail on a null primary key. The recreated
   tables default to gen_random_uuid(), which Postgres has had in core since
   13. uuidv7() would read better but landed in Postgres 18, and we are pinned
   to the pg17 pgvector image. Nothing here is ordered by its key, so v4 costs
   us nothing.

3. Alembic does not compare server defaults unless told to, so it missed
   otp_codes.created_at moving from now() to clock_timestamp(). That one is
   not cosmetic. "Newest code for this user" used to order on
   (created_at, otp_id), because now() returns the time the *transaction*
   started and two codes written together tie on it. A random UUID cannot
   break that tie, so the guarantee moved into the column itself:
   clock_timestamp() advances mid-transaction.

No knowledge base table is touched. The Computed tsvector column, the GIN
index and the pgvector index are all left alone, which is why this file is
reviewed by hand rather than trusted as generated (see a7c31f9d2b04).

"""
from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = '5e82cf5ec9e3'
down_revision: str | None = 'a7c31f9d2b04'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # --- New tables --------------------------------------------------------
    op.create_table('inquiries',
    sa.Column('inquiry_id', sa.UUID(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('thread_id', sa.String(length=128), nullable=False),
    sa.Column('question', sa.Text(), nullable=False),
    sa.Column('answer', sa.Text(), nullable=False),
    sa.Column('asked_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.PrimaryKeyConstraint('inquiry_id')
    )
    op.create_index(op.f('ix_inquiries_thread_id'), 'inquiries', ['thread_id'], unique=False)
    op.create_table('user_summaries',
    sa.Column('user_national_id', sa.String(length=14), nullable=False),
    sa.Column('summary', sa.Text(), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['user_national_id'], ['users.user_national_id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('user_national_id')
    )
    op.drop_index(op.f('ix_messages_chat_id'), table_name='messages')
    op.drop_table('messages')
    op.drop_index(op.f('ix_tickets_user_national_id'), table_name='tickets')
    op.drop_table('tickets')
    op.drop_index(op.f('ix_chat_summaries_user_national_id'), table_name='chat_summaries')
    op.drop_table('chat_summaries')
    op.drop_index(op.f('ix_chats_user_national_id'), table_name='chats')
    op.drop_table('chats')

    # --- OTP tables: new keys, so drop and recreate ------------------------
    # Replaces the alter_column pair autogenerate produced. Dropping the table
    # also takes its owned sequence with it, which an alter_column would have
    # left behind as an orphan still defaulting the old column.
    op.drop_index(op.f('ix_otp_verifications_user_national_id'), table_name='otp_verifications')
    op.drop_index(op.f('ix_otp_verifications_thread_id'), table_name='otp_verifications')
    op.drop_table('otp_verifications')
    op.drop_index(op.f('ix_otp_codes_user_national_id'), table_name='otp_codes')
    op.drop_index('ix_otp_codes_user_created', table_name='otp_codes')
    op.drop_table('otp_codes')

    op.create_table('otp_codes',
    sa.Column('otp_id', sa.UUID(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('user_national_id', sa.String(length=14), nullable=False),
    sa.Column('code', sa.String(length=16), nullable=False),
    sa.Column('sent_to', sa.String(length=255), nullable=False),
    # clock_timestamp(), not now(). See point 3 in the module docstring.
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('clock_timestamp()'), nullable=False),
    sa.Column('expires_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('wrong_attempts', sa.Integer(), server_default='0', nullable=False),
    sa.Column('consumed_at', sa.DateTime(timezone=True), nullable=True),
    sa.ForeignKeyConstraint(['user_national_id'], ['users.user_national_id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('otp_id')
    )
    op.create_index('ix_otp_codes_user_created', 'otp_codes', ['user_national_id', 'created_at'], unique=False)
    op.create_index(op.f('ix_otp_codes_user_national_id'), 'otp_codes', ['user_national_id'], unique=False)

    op.create_table('otp_verifications',
    sa.Column('verification_id', sa.UUID(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('thread_id', sa.String(length=128), nullable=False),
    sa.Column('user_national_id', sa.String(length=14), nullable=False),
    sa.Column('verified_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('verified_until', sa.DateTime(timezone=True), nullable=False),
    sa.ForeignKeyConstraint(['user_national_id'], ['users.user_national_id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('verification_id'),
    sa.UniqueConstraint('thread_id', 'user_national_id', name='uq_otp_verifications_thread_user')
    )
    op.create_index(op.f('ix_otp_verifications_thread_id'), 'otp_verifications', ['thread_id'], unique=False)
    op.create_index(op.f('ix_otp_verifications_user_national_id'), 'otp_verifications', ['user_national_id'], unique=False)


def downgrade() -> None:
    """Restores the old shape. Does NOT restore rows.

    The four dropped tables come back empty, and so do the two OTP tables,
    whose contents were expendable by design. Downgrade to get the old schema
    back, never to get old data back.
    """
    # --- OTP tables back to serial keys ------------------------------------
    op.drop_index(op.f('ix_otp_verifications_user_national_id'), table_name='otp_verifications')
    op.drop_index(op.f('ix_otp_verifications_thread_id'), table_name='otp_verifications')
    op.drop_table('otp_verifications')
    op.drop_index(op.f('ix_otp_codes_user_national_id'), table_name='otp_codes')
    op.drop_index('ix_otp_codes_user_created', table_name='otp_codes')
    op.drop_table('otp_codes')

    op.create_table('otp_codes',
    sa.Column('otp_id', sa.INTEGER(), autoincrement=True, nullable=False),
    sa.Column('user_national_id', sa.VARCHAR(length=14), autoincrement=False, nullable=False),
    sa.Column('code', sa.VARCHAR(length=16), autoincrement=False, nullable=False),
    sa.Column('sent_to', sa.VARCHAR(length=255), autoincrement=False, nullable=False),
    sa.Column('created_at', postgresql.TIMESTAMP(timezone=True), server_default=sa.text('now()'), autoincrement=False, nullable=False),
    sa.Column('expires_at', postgresql.TIMESTAMP(timezone=True), autoincrement=False, nullable=False),
    sa.Column('attempts', sa.INTEGER(), server_default=sa.text('0'), autoincrement=False, nullable=False),
    sa.Column('consumed_at', postgresql.TIMESTAMP(timezone=True), autoincrement=False, nullable=True),
    sa.ForeignKeyConstraint(['user_national_id'], ['users.user_national_id'], name=op.f('otp_codes_user_national_id_fkey'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('otp_id', name=op.f('otp_codes_pkey'))
    )
    op.create_index('ix_otp_codes_user_created', 'otp_codes', ['user_national_id', 'created_at'], unique=False)
    op.create_index(op.f('ix_otp_codes_user_national_id'), 'otp_codes', ['user_national_id'], unique=False)

    op.create_table('otp_verifications',
    sa.Column('verification_id', sa.INTEGER(), autoincrement=True, nullable=False),
    sa.Column('thread_id', sa.VARCHAR(length=128), autoincrement=False, nullable=False),
    sa.Column('user_national_id', sa.VARCHAR(length=14), autoincrement=False, nullable=False),
    sa.Column('verified_at', postgresql.TIMESTAMP(timezone=True), server_default=sa.text('now()'), autoincrement=False, nullable=False),
    sa.Column('verified_until', postgresql.TIMESTAMP(timezone=True), autoincrement=False, nullable=False),
    sa.ForeignKeyConstraint(['user_national_id'], ['users.user_national_id'], name=op.f('otp_verifications_user_national_id_fkey'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('verification_id', name=op.f('otp_verifications_pkey')),
    sa.UniqueConstraint('thread_id', 'user_national_id', name='uq_otp_verifications_thread_user')
    )
    op.create_index(op.f('ix_otp_verifications_thread_id'), 'otp_verifications', ['thread_id'], unique=False)
    op.create_index(op.f('ix_otp_verifications_user_national_id'), 'otp_verifications', ['user_national_id'], unique=False)

    # --- The four dropped tables -------------------------------------------
    op.create_table('chats',
    sa.Column('chat_id', sa.INTEGER(), autoincrement=True, nullable=False),
    sa.Column('user_national_id', sa.VARCHAR(length=14), autoincrement=False, nullable=False),
    sa.Column('source', sa.VARCHAR(length=50), autoincrement=False, nullable=False),
    sa.Column('started_at', postgresql.TIMESTAMP(timezone=True), server_default=sa.text('now()'), autoincrement=False, nullable=False),
    sa.ForeignKeyConstraint(['user_national_id'], ['users.user_national_id'], name=op.f('chats_user_national_id_fkey'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('chat_id', name=op.f('chats_pkey'))
    )
    op.create_index(op.f('ix_chats_user_national_id'), 'chats', ['user_national_id'], unique=False)
    op.create_table('chat_summaries',
    sa.Column('summary_id', sa.INTEGER(), autoincrement=True, nullable=False),
    sa.Column('user_national_id', sa.VARCHAR(length=14), autoincrement=False, nullable=False),
    sa.Column('content', sa.TEXT(), autoincrement=False, nullable=False),
    sa.ForeignKeyConstraint(['user_national_id'], ['users.user_national_id'], name=op.f('chat_summaries_user_national_id_fkey'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('summary_id', name=op.f('chat_summaries_pkey'))
    )
    op.create_index(op.f('ix_chat_summaries_user_national_id'), 'chat_summaries', ['user_national_id'], unique=False)
    op.create_table('tickets',
    sa.Column('ticket_id', sa.VARCHAR(length=64), autoincrement=False, nullable=False),
    sa.Column('user_national_id', sa.VARCHAR(length=14), autoincrement=False, nullable=False),
    sa.Column('category', sa.VARCHAR(length=50), autoincrement=False, nullable=False),
    sa.Column('subject', sa.VARCHAR(length=50), autoincrement=False, nullable=False),
    sa.Column('content', sa.TEXT(), autoincrement=False, nullable=False),
    sa.Column('status', sa.VARCHAR(length=20), autoincrement=False, nullable=False),
    sa.Column('source', sa.VARCHAR(length=50), autoincrement=False, nullable=False),
    sa.Column('program_name', sa.VARCHAR(length=100), autoincrement=False, nullable=True),
    sa.Column('opened_at', postgresql.TIMESTAMP(timezone=True), server_default=sa.text('now()'), autoincrement=False, nullable=False),
    sa.Column('updated_at', postgresql.TIMESTAMP(timezone=True), autoincrement=False, nullable=True),
    sa.ForeignKeyConstraint(['user_national_id'], ['users.user_national_id'], name=op.f('tickets_user_national_id_fkey'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('ticket_id', name=op.f('tickets_pkey'))
    )
    op.create_index(op.f('ix_tickets_user_national_id'), 'tickets', ['user_national_id'], unique=False)
    op.create_table('messages',
    sa.Column('message_id', sa.INTEGER(), autoincrement=True, nullable=False),
    sa.Column('chat_id', sa.INTEGER(), autoincrement=False, nullable=False),
    sa.Column('type', sa.VARCHAR(length=20), autoincrement=False, nullable=False),
    sa.Column('content', sa.TEXT(), autoincrement=False, nullable=False),
    sa.Column('sent_at', postgresql.TIMESTAMP(timezone=True), server_default=sa.text('now()'), autoincrement=False, nullable=False),
    sa.ForeignKeyConstraint(['chat_id'], ['chats.chat_id'], name=op.f('messages_chat_id_fkey'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('message_id', name=op.f('messages_pkey'))
    )
    op.create_index(op.f('ix_messages_chat_id'), 'messages', ['chat_id'], unique=False)
    op.drop_table('user_summaries')
    op.drop_index(op.f('ix_inquiries_thread_id'), table_name='inquiries')
    op.drop_table('inquiries')
