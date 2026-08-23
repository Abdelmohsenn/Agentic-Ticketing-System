"""
schemas.py (admin panel)

The shape of the ITI information staff can edit, and how it renders into the
system prompt.

Every field is optional. Staff fill in what they know, and only the fields that
have a value reach the prompt — a half-filled form must never produce a prompt
full of blank headings, and it must never wipe facts by omission.

Field order in `ITIInfo` is the order the facts appear in the prompt, so the
class reads top to bottom the way the rendered list does.
"""

from __future__ import annotations

from pydantic import Field

from app.schemas import AppModel


class BranchTracks(AppModel):
    """Which tracks a given branch runs — the tracks on offer differ per branch."""

    branch: str = Field(description="Branch name, e.g. 'Smart Village' or 'Assiut'.")
    tracks: list[str] = Field(
        default_factory=list,
        description="Tracks available at this branch.",
    )

    def render(self) -> str:
        if not self.tracks:
            return self.branch
        return f"{self.branch}: {', '.join(self.tracks)}"


class ProgramInfo(AppModel):
    """A program, how long it runs, and how it is delivered.

    Length and delivery belong to the program rather than to ITI as a whole,
    because they differ per program: a nine-month track and a summer hackathon
    share neither a duration nor a delivery mode. Both are optional -- a program
    can be announced before either is decided.
    """

    name: str = Field(description="Program name, e.g. 'Nine Months Professional Training'.")
    duration: str | None = Field(
        default=None,
        description="How long this program runs, e.g. '9 months'. Optional.",
    )
    delivery_mode: str | None = Field(
        default=None,
        description="How this program runs: online, on-site, or blended. Optional.",
    )

    def render(self) -> str:
        details = [detail for detail in (self.duration, self.delivery_mode) if detail]
        if not details:
            return self.name
        return f"{self.name} ({', '.join(details)})"


class ITIInfo(AppModel):
    """
    ITI facts injected into the system prompt.

    """

    # --- Core institutional facts ---
    about: str | None = Field(default=None, description="What ITI is, in a sentence or two.")
    mission: str | None = Field(default=None, description="ITI's mission or purpose.")
    affiliation: str | None = Field(default=None, description="Parent body, e.g. an affiliate of MCIT.")
    founded: str | None = Field(default=None, description="Year or date ITI was established.")

    # --- Program facts ---
    programs: list[ProgramInfo] = Field(
        default_factory=list,
        description="Programs ITI offers, each with its own delivery mode.",
    )
    funding: str | None = Field(default=None, description="Who funds it and what applicants pay.")
    eligibility: str | None = Field(default=None, description="Who may apply.")

    tracks: list[str] = Field(
        default_factory=list,
        description="Every track ITI offers. The total is counted from this list, never typed.",
    )

    @property
    def total_tracks(self) -> str:
        """How many tracks there are, counted rather than stored.

        "How many tracks do you offer?" is a common question, and counting a
        semicolon-separated list of names is the kind of arithmetic a model
        gets wrong. Stating the number outright removes the need to count.
        Derived from `tracks` so a track added to the list can never leave a
        hand-typed total behind, disagreeing with it.
        """
        return str(len(self.tracks)) if self.tracks else ""

    # --- Logistics ---
    branches: list[str] = Field(default_factory=list, description="Branch locations.")
    branch_tracks: list[BranchTracks] = Field(
        default_factory=list,
        description="Which tracks run at which branch.",
    )

    # --- Dates ---
    admission_starts: str | None = Field(default=None, description="When applications open.")
    admission_ends: str | None = Field(default=None, description="When applications close.")
    program_starts: str | None = Field(default=None, description="When the training itself begins.")
    application_portal: str | None = Field(default=None, description="Where to apply.")

    # --- Contact ---
    official_website: str | None = Field(
        default=None,
        description="The one official ITI website. Never more than one.",
    )
    maharatech_website: str | None = Field(
        default=None,
        description="Mahara-Tech, ITI's free online learning platform. Separate from the main site.",
    )
    ticket_portal: str | None = Field(
        default=None,
        description="Where the public opens a ticket themselves, e.g. the Zoho Desk form.",
    )
    contact_email: str | None = Field(default=None, description="Public contact email.")
    contact_phone: str | None = Field(default=None, description="Public contact phone.")
    social_links: list[str] = Field(default_factory=list, description="Official social media pages.")


FIELD_LABELS: dict[str, str] = { # changeable fields
    "about": "About ITI",
    "mission": "Mission",
    "affiliation": "Affiliation",
    "founded": "Founded",
    "programs": "Programs offered",
    "funding": "Funding and fees",
    "eligibility": "Who may apply",
    "total_tracks": "Total number of tracks",
    "tracks": "Tracks offered",
    "branches": "Branches",
    "branch_tracks": "Tracks by branch",
    "admission_starts": "Admission opens",
    "admission_ends": "Admission closes",
    "program_starts": "Program starts",
    "application_portal": "How to apply",
    "official_website": "Official ITI website (only one)",
    "maharatech_website": "Mahara-Tech website (free online courses)",
    "ticket_portal": "Ticket page",
    "contact_email": "Contact email",
    "contact_phone": "Contact phone",
    "social_links": "Social media",
}

INFO_HEADING = "Information about ITI:"


def _render_value(value: object) -> str:
    """Flattens a field value to one line, or "" when there is nothing to show."""
    if value is None:
        return ""

    if isinstance(value, BranchTracks):
        return value.render()

    if isinstance(value, ProgramInfo):
        return value.render()

    if isinstance(value, list):
        parts = [_render_value(item) for item in value]
        return "; ".join(part for part in parts if part)

    return " ".join(str(value).split())


def render_info(info: ITIInfo) -> str:
    """
    Renders the populated fields as the numbered list the prompt expects.
    """
    lines: list[str] = []

    for field_name, label in FIELD_LABELS.items():
        rendered = _render_value(getattr(info, field_name, None))
        if rendered:
            lines.append(f"{len(lines) + 1} - {label}: {rendered}")

    if not lines:
        return ""

    return "\n".join([INFO_HEADING, *lines])
