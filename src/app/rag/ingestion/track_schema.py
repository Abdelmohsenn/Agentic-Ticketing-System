"""The shape of one track in the knowledge base.

This module, not data/kb_sources/schemas/Tracks_Schema.json, is the contract the
extractor works against. The JSON Schema file describes the whole knowledge base
using placeholder property names ("<Track Name>"), so it cannot be handed to a
model as the definition of a single track, and it has already drifted from the
data once: it calls the curriculum section "Program Content" where all 32 tracks
call it "Program Total Courses and Content". That name is load-bearing --
SECTION_KEYWORDS in question_routing.py routes on it, and the ingestion
pipeline's course splitter keys on the shape beneath it -- so the names here
follow the data. tests/rag/test_track_schema.py asserts the two stay in step.

Everything is optional. A source document may genuinely not mention prerequisite
resources, and a required field only teaches the model to invent one.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class _Section(BaseModel):
    # populate_by_name so the model can be built either from the JSON's spaced
    # keys or from the field names, and by_alias on dump writes the spaced keys
    # back exactly as the rest of the file has them.
    model_config = ConfigDict(populate_by_name=True, extra="ignore")


class ProgramDetails(_Section):
    total_hours: str | None = Field(default=None, alias="Total Hours")
    delivery_mode: str | None = Field(default=None, alias="Delivery Mode")
    delivery_details: str | None = Field(default=None, alias="Delivery Details")


class Certifications(_Section):
    minimum_required: str | None = Field(default=None, alias="Minimum Certifications Required")
    earned: list[str] = Field(default_factory=list, alias="Certifications Earned")
    student_deliverable: str | None = Field(default=None, alias="Student Deliverable")


class SelectionStep(_Section):
    step_number: str | None = Field(default=None, alias="Step Number")
    stage_name: str | None = Field(default=None, alias="Stage Name")
    description: str | None = Field(default=None, alias="Description")


class WhoMayApply(_Section):
    eligible_majors: list[str] = Field(default_factory=list, alias="Eligible Majors")
    minimum_grade: str | None = Field(default=None, alias="Minimum Grade")
    # Only one track uses this today (Cross Platform Mobile App Development,
    # noting a programming prerequisite), but it is real eligibility text. Left
    # out of the model it would be dropped on the first re-upload of that track.
    notes: str | None = Field(default=None, alias="Notes")


class ContentCategory(_Section):
    """One block of a track's curriculum, e.g. "Core Courses".

    How many blocks a track has, and what they are called, varies by track: most
    have the familiar four (Fundamental Courses, Core Courses, Soft Skills,
    Graduation Project) but others run to five, six or eight, with names
    specific to the discipline -- "BIM for Architects", "Telco-Cloud Core",
    "2D Presentation Techniques". Across the 32 tracks there are 33 distinct
    block names. So the extractor must take the blocks the document actually
    presents rather than expecting a fixed set.

    The fields below, by contrast, are uniform: every one of the 147 blocks in
    the knowledge base carries exactly these four. The ingestion pipeline
    detects the shape structurally -- a list whose items all carry "Category"
    and "Key Courses" -- and splits it into one chunk per block. Renaming
    either of those two silently turns that split back off, collapsing a whole
    curriculum into one chunk.
    """

    category: str | None = Field(default=None, alias="Category")
    hours: str | None = Field(default=None, alias="Hours")
    percentage: str | None = Field(default=None, alias="Percentage")
    key_courses: list[str] = Field(default_factory=list, alias="Key Courses")


class PrerequisiteResource(_Section):
    resource_name: str | None = Field(default=None, alias="Resource Name")
    url: str | None = Field(default=None, alias="URL")


class ApplicationInformation(_Section):
    application_portal: str | None = Field(default=None, alias="Application Portal")
    application_details: str | None = Field(default=None, alias="Application Details")


class TrackDocument(_Section):
    """The ten content sections of a track.

    Deliberately no Track_ID, track name or folder: those identify the track and
    are owned by the server. A model free to rename a track could make it
    unreachable, since retrieval scopes by the track name stored in chunk
    metadata.
    """

    track_overview: str | None = Field(default=None, alias="Track Overview")
    job_profiles: list[str] = Field(default_factory=list, alias="Job Profiles")
    program_details: ProgramDetails | None = Field(default=None, alias="Program Details")
    where_graduates_work: list[str] = Field(default_factory=list, alias="Where Graduates Work")
    certifications: Certifications | None = Field(default=None, alias="Certifications")
    selection_process: list[SelectionStep] = Field(default_factory=list, alias="Selection Process")
    who_may_apply: WhoMayApply | None = Field(default=None, alias="Who May Apply")
    # Variable length: 4 blocks for most tracks, up to 8 for some. See ContentCategory.
    program_content: list[ContentCategory] = Field(
        default_factory=list, alias="Program Total Courses and Content"
    )
    prerequisite_resources: list[PrerequisiteResource] = Field(
        default_factory=list, alias="Prerequisite Resources"
    )
    application_information: ApplicationInformation | None = Field(
        default=None, alias="Application Information"
    )

    def to_kb_sections(self) -> dict:
        """The track as the knowledge base stores it: spaced keys, no empties.

        Sections the document did not mention are dropped rather than written as
        null or [], so an uploaded document never adds empty sections that the
        chunker would then turn into content-free chunks.
        """
        raw = self.model_dump(by_alias=True, exclude_none=True)
        return {key: value for key, value in raw.items() if value not in ([], {}, "")}


# The section names, in the order the knowledge base lists them. Used by the
# extraction prompt and by the drift test.
SECTION_NAMES: tuple[str, ...] = tuple(
    field.alias for field in TrackDocument.model_fields.values() if field.alias
)
