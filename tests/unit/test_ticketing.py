"""
tests/unit/test_ticketing.py

Unit tests for the ticketing module: Zoho adapter and database integration.

These tests mock the Zoho API and database to test the ticketing flow
without requiring actual external services.

Run with: pytest tests/unit/test_ticketing.py -v
"""

import sys
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime, timezone

import pytest

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------

@pytest.fixture
def mock_settings():
    """Mock settings with Zoho configuration."""
    settings = Mock()
    settings.zoho_client_id = "test_client_id"
    settings.zoho_client_secret = "test_client_secret"
    settings.zoho_refresh_token = "test_refresh_token"
    settings.zoho_dc = "com"
    settings.zoho_org_id = "test_org_id"
    settings.zoho_department_id = "test_dept_id"
    return settings


@pytest.fixture
def sample_ticket_request():
    """Sample ticket request data."""
    return {
        "contact_name": "Ahmed Mohamed",
        "email": "ahmed@example.com",
        "phone": "+201234567890",
        "subject": "Cannot login to portal",
        "description": "I am unable to login to the ITI portal since yesterday.",
        "program_name": "9-month",
        "classification": "Login Issues",
        "personal_id": "12345678901234",
        "channel": "web",
    }


@pytest.fixture
def sample_zoho_ticket_response():
    """Sample Zoho API response for ticket creation."""
    return {
        "id": "1234567890",
        "ticketNumber": "TKT-001",
        "subject": "Cannot login to portal",
        "description": "I am unable to login to the ITI portal since yesterday.",
        "status": "Open",
        "contactId": "contact_123",
        "createdTime": "2026-08-11T10:00:00Z",
        "modifiedTime": "2026-08-11T10:00:00Z",
    }


@pytest.fixture
def sample_zoho_contact_response():
    """Sample Zoho API response for contact search."""
    return {
        "data": [
            {
                "id": "contact_123",
                "firstName": "Ahmed",
                "lastName": "Mohamed",
                "email": "ahmed@example.com",
            }
        ]
    }


# ----------------------------------------------------------------------
# TicketRequest Tests
# ----------------------------------------------------------------------

class TestTicketRequest:
    """Tests for the TicketRequest dataclass."""

    def test_ticket_request_creation(self, sample_ticket_request):
        """Test creating a TicketRequest with all fields."""
        from app.ticketing.zoho.adapter import TicketRequest

        ticket = TicketRequest(
            contact_name=sample_ticket_request["contact_name"],
            email=sample_ticket_request["email"],
            phone=sample_ticket_request["phone"],
            subject=sample_ticket_request["subject"],
            description=sample_ticket_request["description"],
            program_name=sample_ticket_request["program_name"],
            classification=sample_ticket_request["classification"],
            personal_id=sample_ticket_request["personal_id"],
            channel=sample_ticket_request["channel"],
        )

        assert ticket.contact_name == "Ahmed Mohamed"
        assert ticket.email == "ahmed@example.com"
        assert ticket.program_name == "9-month"
        assert ticket.classification == "Login Issues"
        assert ticket.channel == "web"

    def test_ticket_request_defaults(self):
        """Test TicketRequest default values."""
        from app.ticketing.zoho.adapter import TicketRequest

        ticket = TicketRequest(
            contact_name="Test User",
            email="test@example.com",
            phone="123456789",
            subject="Test",
            description="Test description",
            program_name="Others",
            classification="Others",
        )

        assert ticket.personal_id is None
        assert ticket.channel == "web"


# ----------------------------------------------------------------------
# Ticket Model Tests
# ----------------------------------------------------------------------

class TestTicketModel:
    """Tests for the Ticket SQLAlchemy model."""

    def test_ticket_model_creation(self):
        """Test creating a Ticket model instance."""
        from app.ticketing.models import Ticket

        now = datetime.now(timezone.utc)
        ticket = Ticket(
            ticket_id="TKT-001",
            user_national_id="12345678901234",
            category="Login Issues",
            subject="Cannot login",
            content="Full description here",
            status="Open",
            source="web",
            program_name="9-month",
            opened_at=now,
            updated_at=now,
        )

        assert ticket.ticket_id == "TKT-001"
        assert ticket.category == "Login Issues"
        assert ticket.status == "Open"

    def test_ticket_to_dict(self):
        """Test converting Ticket model to dictionary."""
        from app.ticketing.models import Ticket

        now = datetime.now(timezone.utc)
        ticket = Ticket(
            ticket_id="TKT-002",
            user_national_id="98765432109876",
            category="Exam Issues",
            subject="Exam postponement",
            content="Need to postpone my exam",
            status="Open",
            source="whatsapp",
            program_name="Intensive Code Camp",
            opened_at=now,
            updated_at=now,
        )

        ticket_dict = ticket.to_dict()

        assert ticket_dict["ticket_id"] == "TKT-002"
        assert ticket_dict["category"] == "Exam Issues"
        assert ticket_dict["source"] == "whatsapp"
        assert ticket_dict["opened_at"] is not None

    def test_ticket_repr(self):
        """Test Ticket string representation."""
        from app.ticketing.models import Ticket

        ticket = Ticket(
            ticket_id="TKT-003",
            subject="Test Subject",
            status="Closed",
        )

        repr_str = repr(ticket)
        assert "TKT-003" in repr_str
        assert "Test Subject" in repr_str
        assert "Closed" in repr_str


# ----------------------------------------------------------------------
# ZohoDeskAdapter Tests (Mocked)
# ----------------------------------------------------------------------

class TestZohoDeskAdapterMocked:
    """Tests for ZohoDeskAdapter with mocked external dependencies."""

    @patch("app.ticketing.zoho.adapter.settings")
    @patch("app.ticketing.zoho.adapter.zoho_auth")
    @patch("app.ticketing.zoho.adapter.get_session")
    @patch("app.ticketing.zoho.adapter.requests")
    def test_create_ticket_success(
        self,
        mock_requests,
        mock_get_session,
        mock_zoho_auth,
        mock_settings,
        sample_ticket_request,
        sample_zoho_ticket_response,
        sample_zoho_contact_response,
    ):
        """Test successful ticket creation with mocked Zoho API."""
        from app.ticketing.zoho.adapter import ZohoDeskAdapter, TicketRequest

        # Configure mocks
        mock_settings.zoho_dc = "com"
        mock_settings.zoho_org_id = "test_org"
        mock_settings.zoho_department_id = "test_dept"

        mock_zoho_auth.auth_header.return_value = {"Authorization": "Zoho-oauthtoken test"}

        # Mock session context manager
        mock_session = MagicMock()
        mock_get_session.return_value.__enter__ = Mock(return_value=mock_session)
        mock_get_session.return_value.__exit__ = Mock(return_value=False)

        # Mock HTTP responses
        mock_contact_response = Mock()
        mock_contact_response.status_code = 200
        mock_contact_response.json.return_value = sample_zoho_contact_response

        mock_ticket_response = Mock()
        mock_ticket_response.status_code = 201
        mock_ticket_response.json.return_value = sample_zoho_ticket_response

        mock_requests.request.side_effect = [mock_contact_response, mock_ticket_response]

        # Create adapter and ticket
        adapter = ZohoDeskAdapter(dc="com", org_id="test_org")
        ticket_request = TicketRequest(**sample_ticket_request)

        result = adapter.create_ticket(ticket_request)

        assert result["id"] == "1234567890"
        assert result["ticketNumber"] == "TKT-001"
        assert result["status"] == "Open"

    @patch("app.ticketing.zoho.adapter.settings")
    @patch("app.ticketing.zoho.adapter.zoho_auth")
    @patch("app.ticketing.zoho.adapter.requests")
    def test_get_ticket_success(
        self,
        mock_requests,
        mock_zoho_auth,
        mock_settings,
        sample_zoho_ticket_response,
    ):
        """Test successful ticket retrieval with mocked Zoho API."""
        from app.ticketing.zoho.adapter import ZohoDeskAdapter

        mock_settings.zoho_dc = "com"
        mock_settings.zoho_org_id = "test_org"

        mock_zoho_auth.auth_header.return_value = {"Authorization": "Zoho-oauthtoken test"}

        # Mock session for database update
        with patch("app.ticketing.zoho.adapter.get_session") as mock_get_session:
            mock_session = MagicMock()
            mock_session.query.return_value.filter.return_value.first.return_value = None
            mock_get_session.return_value.__enter__ = Mock(return_value=mock_session)
            mock_get_session.return_value.__exit__ = Mock(return_value=False)

            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = sample_zoho_ticket_response
            mock_requests.request.return_value = mock_response

            adapter = ZohoDeskAdapter(dc="com", org_id="test_org")
            result = adapter.get_ticket("1234567890")

            assert result["id"] == "1234567890"
            assert result["subject"] == "Cannot login to portal"

    @patch("app.ticketing.zoho.adapter.settings")
    @patch("app.ticketing.zoho.adapter.zoho_auth")
    @patch("app.ticketing.zoho.adapter.get_session")
    @patch("app.ticketing.zoho.adapter.requests")
    def test_get_ticket_fallback_to_db(
        self,
        mock_requests,
        mock_get_session,
        mock_zoho_auth,
        mock_settings,
    ):
        """Test ticket retrieval falls back to database when Zoho returns 404."""
        from app.ticketing.zoho.adapter import ZohoDeskAdapter
        from app.ticketing.models import Ticket

        mock_settings.zoho_dc = "com"
        mock_settings.zoho_org_id = "test_org"

        mock_zoho_auth.auth_header.return_value = {"Authorization": "Zoho-oauthtoken test"}

        # Mock Zoho returning 404
        mock_response = Mock()
        mock_response.status_code = 404
        mock_requests.request.return_value = mock_response

        # Mock database returning a ticket
        now = datetime.now(timezone.utc)
        db_ticket = Ticket(
            ticket_id="DB-001",
            subject="DB Ticket",
            status="Closed",
            category="Others",
            content="From database",
            source="web",
            program_name="9-month",
            opened_at=now,
            updated_at=now,
        )

        mock_session = MagicMock()
        mock_session.query.return_value.filter.return_value.first.return_value = db_ticket
        mock_get_session.return_value.__enter__ = Mock(return_value=mock_session)
        mock_get_session.return_value.__exit__ = Mock(return_value=False)

        adapter = ZohoDeskAdapter(dc="com", org_id="test_org")
        result = adapter.get_ticket("DB-001")

        assert result["ticket_id"] == "DB-001"
        assert result["subject"] == "DB Ticket"
        assert result["status"] == "Closed"

    @patch("app.ticketing.zoho.adapter.settings")
    @patch("app.ticketing.zoho.adapter.zoho_auth")
    @patch("app.ticketing.zoho.adapter.get_session")
    @patch("app.ticketing.zoho.adapter.requests")
    def test_get_ticket_not_found_anywhere(
        self,
        mock_requests,
        mock_get_session,
        mock_zoho_auth,
        mock_settings,
    ):
        """Test ticket retrieval raises error when not found in Zoho or DB."""
        from app.ticketing.zoho.adapter import ZohoDeskAdapter, ZohoAdapterError

        mock_settings.zoho_dc = "com"
        mock_settings.zoho_org_id = "test_org"

        mock_zoho_auth.auth_header.return_value = {"Authorization": "Zoho-oauthtoken test"}

        # Mock Zoho returning 404
        mock_response = Mock()
        mock_response.status_code = 404
        mock_requests.request.return_value = mock_response

        # Mock database returning None
        mock_session = MagicMock()
        mock_session.query.return_value.filter.return_value.first.return_value = None
        mock_get_session.return_value.__enter__ = Mock(return_value=mock_session)
        mock_get_session.return_value.__exit__ = Mock(return_value=False)

        adapter = ZohoDeskAdapter(dc="com", org_id="test_org")

        with pytest.raises(ZohoAdapterError, match="not found"):
            adapter.get_ticket("NONEXISTENT")


# ----------------------------------------------------------------------
# Tool Handler Tests
# ----------------------------------------------------------------------

class TestToolHandlers:
    """Tests for the agent tool handlers."""

    @patch("app.agent.tools.definitions.zoho_desk")
    def test_handle_create_ticket_success(
        self,
        mock_zoho_desk,
        sample_ticket_request,
        sample_zoho_ticket_response,
    ):
        """Test create_ticket tool handler success."""
        from app.agent.tools.definitions import handle_create_ticket

        mock_zoho_desk.create_ticket.return_value = sample_zoho_ticket_response

        result = handle_create_ticket(sample_ticket_request)

        assert result["success"] is True
        assert result["ticket_id"] == "1234567890"
        assert result["ticket_number"] == "TKT-001"
        assert result["status"] == "Open"
        mock_zoho_desk.create_ticket.assert_called_once()

    @patch("app.agent.tools.definitions.zoho_desk")
    def test_handle_create_ticket_missing_field(self, mock_zoho_desk):
        """Test create_ticket tool handler with missing required field."""
        from app.agent.tools.definitions import handle_create_ticket, ToolExecutionError

        incomplete_request = {
            "contact_name": "Test User",
            # Missing other required fields
        }

        with pytest.raises(ToolExecutionError, match="Missing required field"):
            handle_create_ticket(incomplete_request)

    @patch("app.agent.tools.definitions.zoho_desk")
    def test_handle_get_ticket_success(
        self,
        mock_zoho_desk,
        sample_zoho_ticket_response,
    ):
        """Test get_ticket tool handler success."""
        from app.agent.tools.definitions import handle_get_ticket

        mock_zoho_desk.get_ticket.return_value = sample_zoho_ticket_response

        result = handle_get_ticket({"ticket_id": "1234567890"})

        assert result["success"] is True
        assert result["ticket_id"] == "1234567890"
        assert result["subject"] == "Cannot login to portal"
        mock_zoho_desk.get_ticket.assert_called_once_with("1234567890")

    @patch("app.agent.tools.definitions.zoho_desk")
    def test_handle_get_ticket_missing_id(self, mock_zoho_desk):
        """Test get_ticket tool handler with missing ticket_id."""
        from app.agent.tools.definitions import handle_get_ticket, ToolExecutionError

        with pytest.raises(ToolExecutionError, match="ticket_id is required"):
            handle_get_ticket({})

    @patch("app.agent.tools.definitions.zoho_desk")
    def test_handle_get_ticket_not_found(self, mock_zoho_desk):
        """Test get_ticket tool handler when ticket not found."""
        from app.agent.tools.definitions import handle_get_ticket, ToolExecutionError
        from app.ticketing import ZohoAdapterError

        mock_zoho_desk.get_ticket.side_effect = ZohoAdapterError("Ticket not found")

        with pytest.raises(ToolExecutionError, match="Failed to retrieve ticket"):
            handle_get_ticket({"ticket_id": "NONEXISTENT"})


# ----------------------------------------------------------------------
# Tool Execution Tests
# ----------------------------------------------------------------------

class TestToolExecution:
    """Tests for the execute_tool_call function."""

    @patch("app.agent.tools.definitions.zoho_desk")
    def test_execute_create_ticket(
        self,
        mock_zoho_desk,
        sample_ticket_request,
        sample_zoho_ticket_response,
    ):
        """Test execute_tool_call for create_ticket."""
        from app.agent.tools.definitions import execute_tool_call

        mock_zoho_desk.create_ticket.return_value = sample_zoho_ticket_response

        result = execute_tool_call("create_ticket", sample_ticket_request)

        assert result["success"] is True
        assert result["ticket_id"] == "1234567890"

    @patch("app.agent.tools.definitions.zoho_desk")
    def test_execute_get_ticket(self, mock_zoho_desk, sample_zoho_ticket_response):
        """Test execute_tool_call for get_ticket."""
        from app.agent.tools.definitions import execute_tool_call

        mock_zoho_desk.get_ticket.return_value = sample_zoho_ticket_response

        result = execute_tool_call("get_ticket", {"ticket_id": "1234567890"})

        assert result["success"] is True

    def test_execute_unknown_tool(self):
        """Test execute_tool_call with unknown tool name."""
        from app.agent.tools.definitions import execute_tool_call, ToolExecutionError

        with pytest.raises(ToolExecutionError, match="Unknown tool"):
            execute_tool_call("unknown_tool", {})


# ----------------------------------------------------------------------
# Run tests directly
# ----------------------------------------------------------------------

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
