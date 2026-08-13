"""
tests/unit/test_ticketing.py

Unit tests for the ticketing module: Zoho adapter and database integration.

These tests mock the Zoho API and database to test the ticketing flow
without requiring actual external services.

Run with: pytest tests/unit/test_ticketing.py -v
"""

import sys
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------

# create_ticket sits behind the OTP gate, so the handler needs a conversation
# id. These are unit tests with no database, so `verified_chat` stubs the gate
# answer rather than seeding a real verification.
VERIFIED_CONFIG = {"configurable": {"thread_id": "unit-test-thread"}}


@pytest.fixture
def verified_chat():
    """Make the identity gate answer 'yes' without touching the database."""
    with patch(
        "app.agent.tools.definitions.otp_service.is_verified",
        AsyncMock(return_value=True),
    ):
        yield


@pytest.fixture
def unverified_chat():
    """Make the identity gate answer 'no' without touching the database.

    Stubbing the 'no' matters as much as the 'yes'. Left unstubbed, is_verified
    runs a real query against otp_verifications in the database DATABASE_URL
    points at. That passes on a laptop where alembic has been run, and fails in
    CI where the database is empty, which is exactly what happened.
    """
    with patch(
        "app.agent.tools.definitions.otp_service.is_verified",
        AsyncMock(return_value=False),
    ):
        yield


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
# TicketTable Model Tests
# ----------------------------------------------------------------------


class TestTicketTableModel:
    """Tests for the TicketTable SQLAlchemy model."""

    def test_ticket_table_creation(self):
        """Test creating a TicketTable model instance."""
        from app.models import TicketTable

        now = datetime.now(UTC)
        ticket = TicketTable(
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

    def test_ticket_table_fields(self):
        """Test TicketTable has all expected fields."""
        from app.models import TicketTable

        now = datetime.now(UTC)
        ticket = TicketTable(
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

        assert ticket.ticket_id == "TKT-002"
        assert ticket.category == "Exam Issues"
        assert ticket.source == "whatsapp"
        assert ticket.program_name == "Intensive Code Camp"
        assert ticket.opened_at is not None


# ----------------------------------------------------------------------
# ZohoDeskAdapter Tests (Mocked)
# ----------------------------------------------------------------------


class TestZohoDeskAdapterMocked:
    """Tests for ZohoDeskAdapter with mocked external dependencies."""

    @pytest.fixture
    def mock_auth_manager(self):
        """Create a mock auth manager with async methods."""
        auth = Mock()
        auth.auth_header = AsyncMock(return_value={"Authorization": "Zoho-oauthtoken test"})
        auth.force_refresh = AsyncMock(return_value="new_token")
        return auth

    async def test_create_ticket_success(
        self,
        mock_settings,
        mock_auth_manager,
        sample_ticket_request,
        sample_zoho_ticket_response,
        sample_zoho_contact_response,
    ):
        """Test successful ticket creation with mocked Zoho API."""
        from app.ticketing.zoho.adapter import TicketRequest, ZohoDeskAdapter

        with patch("app.ticketing.zoho.adapter.get_settings", return_value=mock_settings):
            adapter = ZohoDeskAdapter(
                dc="com",
                org_id="test_org",
                auth_manager=mock_auth_manager,
            )

        # Mock HTTP responses
        mock_contact_response = httpx.Response(
            status_code=200,
            json=sample_zoho_contact_response,
        )
        mock_ticket_response = httpx.Response(
            status_code=201,
            json=sample_zoho_ticket_response,
        )

        async def mock_request(method, url, **kwargs):
            if "contacts/search" in url:
                return mock_contact_response
            elif "tickets" in url:
                return mock_ticket_response
            raise ValueError(f"Unexpected URL: {url}")

        with patch("httpx.AsyncClient") as mock_client_class:
            mock_client = AsyncMock()
            mock_client.request = AsyncMock(side_effect=mock_request)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client

            ticket_request = TicketRequest(**sample_ticket_request)
            result = await adapter.create_ticket(ticket_request)

        assert result["id"] == "1234567890"
        assert result["ticketNumber"] == "TKT-001"
        assert result["status"] == "Open"

    async def test_get_ticket_success(
        self,
        mock_settings,
        mock_auth_manager,
        sample_zoho_ticket_response,
    ):
        """Test successful ticket retrieval with mocked Zoho API."""
        from app.ticketing.zoho.adapter import ZohoDeskAdapter

        with patch("app.ticketing.zoho.adapter.get_settings", return_value=mock_settings):
            adapter = ZohoDeskAdapter(
                dc="com",
                org_id="test_org",
                auth_manager=mock_auth_manager,
            )

        mock_response = httpx.Response(
            status_code=200,
            json=sample_zoho_ticket_response,
        )

        with patch("httpx.AsyncClient") as mock_client_class:
            mock_client = AsyncMock()
            mock_client.request = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client

            result = await adapter.get_ticket("1234567890")

        assert result["id"] == "1234567890"
        assert result["subject"] == "Cannot login to portal"

    async def test_get_ticket_fallback_to_db(
        self,
        mock_settings,
        mock_auth_manager,
    ):
        """Test ticket retrieval falls back to database when Zoho returns 404."""
        from app.models import TicketTable
        from app.ticketing.zoho.adapter import ZohoDeskAdapter

        with patch("app.ticketing.zoho.adapter.get_settings", return_value=mock_settings):
            adapter = ZohoDeskAdapter(
                dc="com",
                org_id="test_org",
                auth_manager=mock_auth_manager,
            )

        # Mock Zoho returning 404
        mock_response = httpx.Response(status_code=404, text="Not Found")

        # Mock database returning a ticket
        now = datetime.now(UTC)
        db_ticket = TicketTable(
            ticket_id="DB-001",
            user_national_id="12345678901234",
            subject="DB Ticket",
            status="Closed",
            category="Others",
            content="From database",
            source="web",
            program_name="9-month",
            opened_at=now,
            updated_at=now,
        )

        mock_session = AsyncMock()

        with patch("httpx.AsyncClient") as mock_client_class:
            mock_client = AsyncMock()
            mock_client.request = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client

            with patch("app.ticketing.zoho.adapter.ticket_repo") as mock_repo:
                mock_repo.get_ticket = AsyncMock(return_value=db_ticket)

                result = await adapter.get_ticket("DB-001", session=mock_session)

        assert result["ticket_id"] == "DB-001"
        assert result["subject"] == "DB Ticket"
        assert result["status"] == "Closed"

    async def test_get_ticket_not_found_anywhere(
        self,
        mock_settings,
        mock_auth_manager,
    ):
        """Test ticket retrieval raises error when not found in Zoho or DB."""
        from app.ticketing.zoho.adapter import ZohoAdapterError, ZohoDeskAdapter

        with patch("app.ticketing.zoho.adapter.get_settings", return_value=mock_settings):
            adapter = ZohoDeskAdapter(
                dc="com",
                org_id="test_org",
                auth_manager=mock_auth_manager,
            )

        # Mock Zoho returning 404
        mock_response = httpx.Response(status_code=404, text="Not Found")

        mock_session = AsyncMock()

        with patch("httpx.AsyncClient") as mock_client_class:
            mock_client = AsyncMock()
            mock_client.request = AsyncMock(return_value=mock_response)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client

            with patch("app.ticketing.zoho.adapter.ticket_repo") as mock_repo:
                mock_repo.get_ticket = AsyncMock(return_value=None)

                with pytest.raises(ZohoAdapterError, match="not found"):
                    await adapter.get_ticket("NONEXISTENT", session=mock_session)

    async def test_create_ticket_with_db_persistence(
        self,
        mock_settings,
        mock_auth_manager,
        sample_ticket_request,
        sample_zoho_ticket_response,
        sample_zoho_contact_response,
    ):
        """Test that create_ticket saves to database when session is provided."""
        from app.models import TicketTable
        from app.ticketing.zoho.adapter import TicketRequest, ZohoDeskAdapter

        with patch("app.ticketing.zoho.adapter.get_settings", return_value=mock_settings):
            adapter = ZohoDeskAdapter(
                dc="com",
                org_id="test_org",
                auth_manager=mock_auth_manager,
            )

        # Mock HTTP responses
        mock_contact_response = httpx.Response(
            status_code=200,
            json=sample_zoho_contact_response,
        )
        mock_ticket_response = httpx.Response(
            status_code=201,
            json=sample_zoho_ticket_response,
        )

        async def mock_request(method, url, **kwargs):
            if "contacts/search" in url:
                return mock_contact_response
            elif "tickets" in url:
                return mock_ticket_response
            raise ValueError(f"Unexpected URL: {url}")

        mock_session = AsyncMock()
        now = datetime.now(UTC)
        saved_ticket = TicketTable(
            ticket_id="1234567890",
            user_national_id="12345678901234",
            category="Login Issues",
            subject="Cannot login to portal",
            content="I am unable to login to the ITI portal since yesterday.",
            status="Open",
            source="web",
            program_name="9-month",
            opened_at=now,
            updated_at=now,
        )

        with patch("httpx.AsyncClient") as mock_client_class:
            mock_client = AsyncMock()
            mock_client.request = AsyncMock(side_effect=mock_request)
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client_class.return_value = mock_client

            with patch("app.ticketing.zoho.adapter.ticket_repo") as mock_repo:
                mock_repo.save_ticket = AsyncMock(return_value=saved_ticket)

                ticket_request = TicketRequest(**sample_ticket_request)
                result = await adapter.create_ticket(ticket_request, session=mock_session)

                # Verify save_ticket was called
                mock_repo.save_ticket.assert_called_once()

        assert result["id"] == "1234567890"


# ----------------------------------------------------------------------
# Tool Handler Tests
# ----------------------------------------------------------------------


class TestToolHandlers:
    """Tests for the agent tool handlers."""

    async def test_handle_create_ticket_success(
        self,
        sample_ticket_request,
        sample_zoho_ticket_response,
        verified_chat,
    ):
        """Test create_ticket tool handler success."""
        from app.agent.tools.definitions import handle_create_ticket

        mock_adapter = Mock()
        mock_adapter.create_ticket = AsyncMock(return_value=sample_zoho_ticket_response)

        with patch("app.agent.tools.definitions.get_zoho_desk_adapter", return_value=mock_adapter):
            result = await handle_create_ticket(sample_ticket_request, config=VERIFIED_CONFIG)

        assert result["success"] is True
        assert result["ticket_id"] == "1234567890"
        assert result["ticket_number"] == "TKT-001"
        assert result["status"] == "Open"
        mock_adapter.create_ticket.assert_called_once()

    async def test_handle_create_ticket_missing_field(self, verified_chat):
        """Test create_ticket tool handler with missing required field."""
        from app.agent.tools.definitions import ToolExecutionError, handle_create_ticket

        incomplete_request = {
            "contact_name": "Test User",
            # Missing other required fields
        }

        mock_adapter = Mock()
        mock_adapter.create_ticket = AsyncMock()

        with patch("app.agent.tools.definitions.get_zoho_desk_adapter", return_value=mock_adapter):
            with pytest.raises(ToolExecutionError, match="Missing required field"):
                await handle_create_ticket(incomplete_request, config=VERIFIED_CONFIG)

        mock_adapter.create_ticket.assert_not_called()

    async def test_handle_create_ticket_refuses_an_unverified_chat(
        self,
        sample_ticket_request,
        sample_zoho_ticket_response,
        unverified_chat,
    ):
        """The handler is a second door into create_ticket and must not bypass
        the identity gate. No verification, no ticket, and Zoho is never called.
        """
        from app.agent.tools.definitions import ToolExecutionError, handle_create_ticket

        mock_adapter = Mock()
        mock_adapter.create_ticket = AsyncMock(return_value=sample_zoho_ticket_response)

        with patch("app.agent.tools.definitions.get_zoho_desk_adapter", return_value=mock_adapter):
            with pytest.raises(ToolExecutionError, match="REFUSED"):
                await handle_create_ticket(sample_ticket_request, config=VERIFIED_CONFIG)

        mock_adapter.create_ticket.assert_not_called()

    async def test_handle_create_ticket_refuses_without_a_config(
        self,
        sample_ticket_request,
        verified_chat,
    ):
        """No thread id means no conversation to check, so it fails closed."""
        from app.agent.tools.definitions import ToolExecutionError, handle_create_ticket

        with pytest.raises(ToolExecutionError, match="REFUSED"):
            await handle_create_ticket(sample_ticket_request)

    async def test_handle_get_ticket_from_zoho_success(
        self,
        sample_zoho_ticket_response,
    ):
        """Test get_ticket_from_zoho tool handler success."""
        from app.agent.tools.definitions import handle_get_ticket_from_zoho

        mock_adapter = Mock()
        mock_adapter.get_ticket = AsyncMock(return_value=sample_zoho_ticket_response)

        with patch("app.agent.tools.definitions.get_zoho_desk_adapter", return_value=mock_adapter):
            result = await handle_get_ticket_from_zoho({"ticket_id": "1234567890"})

        assert result["success"] is True
        assert result["ticket_id"] == "1234567890"
        assert result["subject"] == "Cannot login to portal"
        mock_adapter.get_ticket.assert_called_once_with("1234567890", session=None)

    async def test_handle_get_ticket_from_zoho_missing_id(self):
        """Test get_ticket_from_zoho tool handler with missing ticket_id."""
        from app.agent.tools.definitions import (
            ToolExecutionError,
            handle_get_ticket_from_zoho,
        )

        with pytest.raises(ToolExecutionError, match="ticket_id is required"):
            await handle_get_ticket_from_zoho({})

    async def test_handle_get_ticket_from_zoho_not_found(self):
        """Test get_ticket_from_zoho tool handler when ticket not found."""
        from app.agent.tools.definitions import (
            ToolExecutionError,
            handle_get_ticket_from_zoho,
        )
        from app.ticketing import ZohoAdapterError

        mock_adapter = Mock()
        mock_adapter.get_ticket = AsyncMock(side_effect=ZohoAdapterError("Ticket not found"))

        with patch("app.agent.tools.definitions.get_zoho_desk_adapter", return_value=mock_adapter):
            with pytest.raises(ToolExecutionError, match="Failed to retrieve ticket"):
                await handle_get_ticket_from_zoho({"ticket_id": "NONEXISTENT"})


# ----------------------------------------------------------------------
# Tool Execution Tests
# ----------------------------------------------------------------------


class TestToolExecution:
    """Tests for the execute_tool_call function."""

    async def test_execute_create_ticket(
        self,
        sample_ticket_request,
        sample_zoho_ticket_response,
        verified_chat,
    ):
        """Test execute_tool_call for create_ticket."""
        from app.agent.tools.definitions import execute_tool_call

        mock_adapter = Mock()
        mock_adapter.create_ticket = AsyncMock(return_value=sample_zoho_ticket_response)

        with patch("app.agent.tools.definitions.get_zoho_desk_adapter", return_value=mock_adapter):
            result = await execute_tool_call(
                "create_ticket", sample_ticket_request, config=VERIFIED_CONFIG
            )

        assert result["success"] is True
        assert result["ticket_id"] == "1234567890"

    async def test_execute_create_ticket_carries_the_gate_through(
        self,
        sample_ticket_request,
        sample_zoho_ticket_response,
    ):
        """execute_tool_call must not become the way around verification."""
        from app.agent.tools.definitions import ToolExecutionError, execute_tool_call

        mock_adapter = Mock()
        mock_adapter.create_ticket = AsyncMock(return_value=sample_zoho_ticket_response)

        with patch("app.agent.tools.definitions.get_zoho_desk_adapter", return_value=mock_adapter):
            with pytest.raises(ToolExecutionError, match="REFUSED"):
                await execute_tool_call("create_ticket", sample_ticket_request)

        mock_adapter.create_ticket.assert_not_called()

    async def test_execute_get_ticket_from_zoho(self, sample_zoho_ticket_response):
        """Test execute_tool_call for get_ticket_from_zoho."""
        from app.agent.tools.definitions import execute_tool_call

        mock_adapter = Mock()
        mock_adapter.get_ticket = AsyncMock(return_value=sample_zoho_ticket_response)

        with patch("app.agent.tools.definitions.get_zoho_desk_adapter", return_value=mock_adapter):
            result = await execute_tool_call("get_ticket_from_zoho", {"ticket_id": "1234567890"})

        assert result["success"] is True

    async def test_execute_unknown_tool(self):
        """Test execute_tool_call with unknown tool name."""
        from app.agent.tools.definitions import ToolExecutionError, execute_tool_call

        with pytest.raises(ToolExecutionError, match="Unknown tool"):
            await execute_tool_call("unknown_tool", {})


# ----------------------------------------------------------------------
# ZohoAuthManager Tests
# ----------------------------------------------------------------------


class TestZohoAuthManager:
    """Tests for ZohoAuthManager async token management."""

    @pytest.fixture
    def mock_auth_settings(self):
        """Mock settings with Zoho auth configuration."""
        settings = Mock()
        settings.zoho_client_id = "test_client_id"
        settings.zoho_client_secret = "test_client_secret"
        settings.zoho_refresh_token = "test_refresh_token"
        settings.zoho_dc = "com"
        return settings

    async def test_get_access_token_refreshes_when_expired(self, mock_auth_settings):
        """Test that get_access_token refreshes token when expired."""
        from app.ticketing.zoho.auth import ZohoAuthManager

        mock_token_response = httpx.Response(
            status_code=200,
            json={"access_token": "new_token", "expires_in": 3600},
        )

        with patch("app.ticketing.zoho.auth.get_settings", return_value=mock_auth_settings):
            with patch("httpx.AsyncClient") as mock_client_class:
                mock_client = AsyncMock()
                mock_client.post = AsyncMock(return_value=mock_token_response)
                mock_client.__aenter__ = AsyncMock(return_value=mock_client)
                mock_client.__aexit__ = AsyncMock(return_value=None)
                mock_client_class.return_value = mock_client

                auth_manager = ZohoAuthManager()
                token = await auth_manager.get_access_token()

        assert token == "new_token"

    async def test_auth_header_returns_correct_format(self, mock_auth_settings):
        """Test that auth_header returns properly formatted header."""
        from app.ticketing.zoho.auth import ZohoAuthManager

        mock_token_response = httpx.Response(
            status_code=200,
            json={"access_token": "test_token_123", "expires_in": 3600},
        )

        with patch("app.ticketing.zoho.auth.get_settings", return_value=mock_auth_settings):
            with patch("httpx.AsyncClient") as mock_client_class:
                mock_client = AsyncMock()
                mock_client.post = AsyncMock(return_value=mock_token_response)
                mock_client.__aenter__ = AsyncMock(return_value=mock_client)
                mock_client.__aexit__ = AsyncMock(return_value=None)
                mock_client_class.return_value = mock_client

                auth_manager = ZohoAuthManager()
                header = await auth_manager.auth_header()

        assert header == {"Authorization": "Zoho-oauthtoken test_token_123"}

    async def test_force_refresh_bypasses_cache(self, mock_auth_settings):
        """Test that force_refresh gets a new token even if cached."""
        from app.ticketing.zoho.auth import ZohoAuthManager

        call_count = 0

        async def mock_post(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            return httpx.Response(
                status_code=200,
                json={"access_token": f"token_{call_count}", "expires_in": 3600},
            )

        with patch("app.ticketing.zoho.auth.get_settings", return_value=mock_auth_settings):
            with patch("httpx.AsyncClient") as mock_client_class:
                mock_client = AsyncMock()
                mock_client.post = AsyncMock(side_effect=mock_post)
                mock_client.__aenter__ = AsyncMock(return_value=mock_client)
                mock_client.__aexit__ = AsyncMock(return_value=None)
                mock_client_class.return_value = mock_client

                auth_manager = ZohoAuthManager()

                # First call should get token_1
                token1 = await auth_manager.get_access_token()
                assert token1 == "token_1"

                # Second call should use cached token (no new HTTP call)
                token2 = await auth_manager.get_access_token()
                assert token2 == "token_1"
                assert call_count == 1  # Still only 1 HTTP call

                # Force refresh should get token_2
                token3 = await auth_manager.force_refresh()
                assert token3 == "token_2"
                assert call_count == 2  # Now 2 HTTP calls


# ----------------------------------------------------------------------
# Run tests directly
# ----------------------------------------------------------------------

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
