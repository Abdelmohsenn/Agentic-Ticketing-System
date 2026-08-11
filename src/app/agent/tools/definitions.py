"""
tools/definitions.py

Tool definitions for the ITI Assistant agent.

These tools interact directly with the Zoho Desk API via the ticketing module's
adapter. Tickets are also persisted to the local database for quick lookups
and offline access.

Field names used in the tool schema (contact_name, program_name,
classification, etc.) match the TicketRequest dataclass in the ticketing
module.
"""

from __future__ import annotations

import logging

from app.ticketing import get_zoho_desk_adapter, TicketRequest, ZohoAdapterError

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# Tool schemas — canonical shape (see llm/base.py), passed to LLMClient.generate()
# ----------------------------------------------------------------------

CREATE_TICKET_TOOL = {
    "name": "create_ticket",
    "description": (
        "Opens a support ticket for a request that requires real action from "
        "an ITI staff member (e.g. password reset, track change, exam or "
        "interview postponement, certificate request). Only call this after "
        "confirming the classification with the user and collecting all "
        "required fields — do not guess or fabricate any field value."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "contact_name": {
                "type": "string",
                "description": "Full name of the applicant.",
            },
            "email": {
                "type": "string",
                "description": "Applicant's email address.",
            },
            "phone": {
                "type": "string",
                "description": "Applicant's phone number.",
            },
            "subject": {
                "type": "string",
                "description": "Short summary of the issue, a few words.",
            },
            "description": {
                "type": "string",
                "description": "The full issue, in the applicant's own words.",
            },
            "program_name": {
                "type": "string",
                "description": "Which ITI program this relates to.",
                "enum": [
                    "Hackathon",
                    "Intensive Code Camp",
                    "Egypt Makes Electronics",
                    "9-month",
                    "Mahara Tech",
                    "Summer Training",
                    "Egypt Makes Electronics (Undergraduates)",
                    "Business Department",
                    "Others",
                ],
            },
            "classification": {
                "type": "string",
                "description": "The ticket category, matching ITI's exact classification list.",
                "enum": [
                    "Login Issues",
                    "Duplicate ID",
                    "Exam Issues",
                    "تظلمات",
                    "Hackathon Issues",
                    "Forget Password",
                    "Verification Problem",
                    "Change Track",
                    "Deleting Track",
                    "Track Availability",
                    "Change Specialization",
                    "Update Data",
                    "Waiting Education Data",
                    "Exam Postponement",
                    "Interview Postponement",
                    "Certificate Request",
                    "Submit Issues",
                    "Result Issues",
                    "Waiting For Interview Result",
                    "Unknown Military Status",
                    "Others",
                ],
            },
            "personal_id": {
                "type": "string",
                "description": "Applicant's national/personal ID (14 digits), if provided.",
            },
            "channel": {
                "type": "string",
                "description": "Source channel of the ticket.",
                "enum": ["web", "whatsapp", "messenger", "email"],
                "default": "web",
            },
        },
        "required": [
            "contact_name",
            "email",
            "phone",
            "subject",
            "description",
            "program_name",
            "classification",
        ],
    },
}

GET_TICKET_TOOL = {
    "name": "get_ticket",
    "description": (
        "Retrieves the current status of an existing support ticket by its "
        "ticket ID. Use this if the user is asking for an update on a ticket "
        "they already opened and has given you the ticket ID/number."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "ticket_id": {
                "type": "string",
                "description": "The Zoho Desk ticket ID to look up.",
            },
        },
        "required": ["ticket_id"],
    },
}

TOOLS = [CREATE_TICKET_TOOL, GET_TICKET_TOOL]


# ----------------------------------------------------------------------
# Handlers — execute tool calls via the Zoho adapter.
# Each handler takes the arguments dict the LLM produced and returns a
# plain dict result that gets sent back to the model as the tool result.
# ----------------------------------------------------------------------

class ToolExecutionError(Exception):
    """Raised when a tool call fails to execute."""


async def handle_create_ticket(arguments: dict, session=None) -> dict:
    """
    Creates a ticket in Zoho Desk and saves it to the local database.

    Arguments from the LLM are mapped to a TicketRequest and passed to
    the Zoho adapter.

    Args:
        arguments: Tool arguments from the LLM
        session: Optional AsyncSession for database persistence
    """
    try:
        ticket_request = TicketRequest(
            contact_name=arguments["contact_name"],
            email=arguments["email"],
            phone=arguments["phone"],
            subject=arguments["subject"],
            description=arguments["description"],
            program_name=arguments["program_name"],
            classification=arguments["classification"],
            personal_id=arguments.get("personal_id"),
            channel=arguments.get("channel", "web"),
        )

        adapter = get_zoho_desk_adapter()
        result = await adapter.create_ticket(ticket_request, session=session)

        logger.info(
            "Ticket created: %s (subject: %s)",
            result.get("id") or result.get("ticketNumber"),
            ticket_request.subject,
        )

        return {
            "success": True,
            "ticket_id": result.get("id") or result.get("ticketNumber"),
            "ticket_number": result.get("ticketNumber"),
            "status": result.get("status", "Open"),
            "message": "Ticket created successfully.",
        }

    except ZohoAdapterError as e:
        logger.error("Ticket creation failed: %s", e)
        raise ToolExecutionError(f"Failed to create ticket: {e}") from e
    except KeyError as e:
        raise ToolExecutionError(f"Missing required field: {e}") from e


async def handle_get_ticket(arguments: dict, session=None) -> dict:
    """
    Retrieves a ticket from Zoho Desk (with local database fallback).

    Args:
        arguments: Tool arguments from the LLM
        session: Optional AsyncSession for database fallback
    """
    ticket_id = arguments.get("ticket_id")
    if not ticket_id:
        raise ToolExecutionError("ticket_id is required.")

    try:
        adapter = get_zoho_desk_adapter()
        result = await adapter.get_ticket(ticket_id, session=session)

        return {
            "success": True,
            "ticket_id": result.get("id") or result.get("ticket_id"),
            "ticket_number": result.get("ticketNumber"),
            "subject": result.get("subject"),
            "status": result.get("status"),
            "description": result.get("description") or result.get("content"),
            "created_time": result.get("createdTime") or result.get("opened_at"),
            "modified_time": result.get("modifiedTime") or result.get("updated_at"),
        }

    except ZohoAdapterError as e:
        logger.error("Ticket retrieval failed for %s: %s", ticket_id, e)
        raise ToolExecutionError(f"Failed to retrieve ticket: {e}") from e


# Dispatch table — maps tool name (as the LLM will send it) to its handler.
TOOL_HANDLERS = {
    "create_ticket": handle_create_ticket,
    "get_ticket": handle_get_ticket,
}


async def execute_tool_call(name: str, arguments: dict, session=None) -> dict:
    """
    Single entry point for running any tool call the LLM produced.
    Raises ToolExecutionError on failure — caller (main agent loop) decides
    how to surface that back to the model/user.

    Args:
        name: The tool name to execute
        arguments: The arguments dict from the LLM
        session: Optional AsyncSession for database operations
    """
    handler = TOOL_HANDLERS.get(name)
    if handler is None:
        raise ToolExecutionError(f"Unknown tool: {name}")
    return await handler(arguments, session=session)