"""
Milvus vector store tools.

Used during Phase 2 (generation) to retrieve similar test patterns
from historical test suites, enabling the assistant to follow
established patterns rather than inventing from scratch.
"""

from __future__ import annotations

import logging

from langchain_core.tools import tool

from qe_agent.config.settings import get_settings

logger = logging.getLogger(__name__)


def _get_embedder():
    """Return the configured embedding model."""
    s = get_settings()
    if s.llm_provider == "openai":
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=s.openai_api_key,
        )
    else:
        # Anthropic doesn't expose embeddings directly; fall back to OpenAI embeddings
        # if openai key is available, else raise.
        if s.openai_api_key:
            from langchain_openai import OpenAIEmbeddings
            return OpenAIEmbeddings(
                model="text-embedding-3-small",
                openai_api_key=s.openai_api_key,
            )
        raise RuntimeError(
            "No embedding model available. Set OPENAI_API_KEY for embeddings."
        )


@tool
def milvus_pattern_search(query: str, tech_stack: str) -> list[dict]:
    """
    Search the Milvus vector store for historically successful test patterns
    similar to the current test generation task.

    Use this before generating tests to find established patterns from prior
    test suites. Results provide code templates and proven structures to follow.

    Args:
        query:      Natural language description of the test pattern needed
                    (e.g. "unit test for payment refund with Mockito mocking").
        tech_stack: Technology identifier to filter results:
                    "pytest", "junit5", "playwright", "cypress", "jest", "k6", "postman".

    Returns:
        List of up to 5 matching patterns, each with:
          - description: what the pattern tests
          - code:        the actual test code template
          - source:      original file/project this came from
          - score:       similarity score (0.0–1.0, higher is more similar)
    """
    try:
        embedder = _get_embedder()
        query_embedding = embedder.embed_query(query)
    except Exception as exc:
        logger.warning("Embedding failed, skipping Milvus search: %s", exc)
        return []

    try:
        from pymilvus import Collection, connections

        s = get_settings()
        connections.connect(
            alias="default",
            host=s.milvus_host,
            port=s.milvus_port,
        )

        collection = Collection(s.milvus_collection_test_patterns)
        collection.load()

        results = collection.search(
            data=[query_embedding],
            anns_field="embedding",
            param={"metric_type": "COSINE", "params": {"ef": 128}},
            limit=5,
            expr=f'tech_stack == "{tech_stack}"',
            output_fields=["description", "code", "tech_stack", "source"],
        )

        patterns = []
        for hit in results[0]:
            patterns.append({
                "description": hit.entity.get("description", ""),
                "code": hit.entity.get("code", ""),
                "tech_stack": hit.entity.get("tech_stack", tech_stack),
                "source": hit.entity.get("source", ""),
                "score": round(hit.score, 4),
            })

        logger.info(
            "milvus_pattern_search returned %d patterns for '%s' (%s)",
            len(patterns), query, tech_stack,
        )
        return patterns

    except Exception as exc:
        logger.error("milvus_pattern_search failed: %s", exc)
        return []


@tool
def test_template_fetcher(tech_stack: str) -> str:
    """
    Fetch a canonical test file template and project conventions for the given tech stack.

    Returns a ready-to-use starter template with correct imports, annotations,
    fixture patterns, and assertion library usage. Use this as the structural
    foundation before generating actual test logic.

    Args:
        tech_stack: One of: "backend" (pytest/junit5), "frontend" (playwright/cypress),
                    "api" (k6/postman), "jest", "pytest", "junit5", "playwright",
                    "cypress", "k6", "postman".

    Returns:
        Template code as a string with inline comments explaining each section.
    """
    templates = {
        "pytest": '''"""
pytest template — follows project conventions.
Run: pytest tests/ -v --cov=src --cov-report=term-missing
"""
import pytest
from unittest.mock import MagicMock, patch, AsyncMock

# ── Fixtures ──────────────────────────────────────────────────────────────────
@pytest.fixture
def mock_dependency():
    """Replace with your dependency."""
    return MagicMock()

@pytest.fixture
def service_under_test(mock_dependency):
    from src.your_module import YourService
    return YourService(dependency=mock_dependency)

# ── Happy path ────────────────────────────────────────────────────────────────
class TestYourService:
    def test_success_case(self, service_under_test, mock_dependency):
        # Arrange
        mock_dependency.some_method.return_value = {"id": 1, "status": "ok"}
        # Act
        result = service_under_test.do_something("input")
        # Assert
        assert result["status"] == "ok"
        mock_dependency.some_method.assert_called_once_with("input")

    def test_raises_on_invalid_input(self, service_under_test):
        with pytest.raises(ValueError, match="expected error message"):
            service_under_test.do_something(None)

    @pytest.mark.parametrize("input_val,expected", [
        ("a", "result_a"),
        ("b", "result_b"),
    ])
    def test_parametrized(self, service_under_test, input_val, expected):
        assert service_under_test.do_something(input_val) == expected
''',

        "junit5": '''// JUnit 5 + Mockito template
import org.junit.jupiter.api.*;
import org.junit.jupiter.api.extension.ExtendWith;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import org.mockito.InjectMocks;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;
import static org.assertj.core.api.Assertions.*;
import static org.mockito.Mockito.*;

@ExtendWith(MockitoExtension.class)
@DisplayName("YourService Unit Tests")
class YourServiceTest {

    @Mock
    private DependencyService dependency;

    @InjectMocks
    private YourService serviceUnderTest;

    @Test
    @DisplayName("should return expected result on valid input")
    void shouldReturnExpectedResultOnValidInput() {
        // Arrange
        when(dependency.fetch("id")).thenReturn(new Result("ok"));
        // Act
        var result = serviceUnderTest.process("id");
        // Assert
        assertThat(result.getStatus()).isEqualTo("ok");
        verify(dependency).fetch("id");
    }

    @Test
    @DisplayName("should throw on null input")
    void shouldThrowOnNullInput() {
        assertThatThrownBy(() -> serviceUnderTest.process(null))
            .isInstanceOf(IllegalArgumentException.class)
            .hasMessageContaining("id must not be null");
    }

    @ParameterizedTest
    @ValueSource(strings = {"", " ", "\\t"})
    void shouldRejectBlankInput(String blank) {
        assertThatThrownBy(() -> serviceUnderTest.process(blank))
            .isInstanceOf(IllegalArgumentException.class);
    }
}
''',

        "playwright": '''// Playwright TypeScript template
import { test, expect, Page } from "@playwright/test";

// Shared setup
test.beforeEach(async ({ page }) => {
    await page.goto(process.env.BASE_URL ?? "http://localhost:3000");
});

test.describe("Feature Name", () => {
    test("should render correctly on load", async ({ page }) => {
        // Use data-testid selectors for stability
        await expect(page.getByTestId("feature-container")).toBeVisible();
        await expect(page.getByTestId("title")).toHaveText("Expected Title");
    });

    test("should complete primary user flow", async ({ page }) => {
        // Arrange: set up state
        await page.getByTestId("input-field").fill("test value");
        // Act
        await page.getByTestId("submit-button").click();
        // Assert: wait for async outcome
        await expect(page.getByTestId("success-message")).toBeVisible({ timeout: 5000 });
    });

    test("should show validation error on empty submit", async ({ page }) => {
        await page.getByTestId("submit-button").click();
        await expect(page.getByTestId("error-message")).toContainText("required");
    });
});
''',

        "k6": '''// k6 API load test template
import http from "k6/http";
import { check, sleep } from "k6";
import { Rate } from "k6/metrics";

const errorRate = new Rate("errors");

export const options = {
    stages: [
        { duration: "30s", target: 10 },  // ramp up
        { duration: "1m",  target: 10 },  // steady state
        { duration: "10s", target: 0  },  // ramp down
    ],
    thresholds: {
        http_req_duration: ["p(95)<500"],
        errors: ["rate<0.01"],
    },
};

const BASE_URL = __ENV.BASE_URL || "http://localhost:8080";
const TOKEN    = __ENV.AUTH_TOKEN || "";

export default function () {
    const headers = {
        "Content-Type": "application/json",
        "Authorization": `Bearer ${TOKEN}`,
    };

    // Happy path
    const res = http.post(
        `${BASE_URL}/api/v1/resource`,
        JSON.stringify({ key: "value" }),
        { headers }
    );

    check(res, {
        "status is 200":            (r) => r.status === 200,
        "response has id":          (r) => JSON.parse(r.body).id !== undefined,
        "response time < 500ms":    (r) => r.timings.duration < 500,
    });

    errorRate.add(res.status !== 200);
    sleep(1);
}
''',
    }

    # Normalize aliases
    alias_map = {
        "backend": "junit5",
        "frontend": "playwright",
        "api": "k6",
        "backend_python": "pytest",
    }
    normalized = alias_map.get(tech_stack.lower(), tech_stack.lower())
    template = templates.get(normalized)

    if template:
        return f"# Template for: {tech_stack}\n{template}"
    return (
        f"No built-in template for '{tech_stack}'. "
        f"Available: {', '.join(templates.keys())}. "
        "Generate tests following project conventions observed in existing test files."
    )


@tool
def postman_template_fetcher() -> str:
    """
    Return a starter Postman collection JSON structure for API testing.

    Use this during Subtask 2.3 when generating Postman-based API tests.
    The collection follows the v2.1 Postman format with environment variables,
    pre-request scripts, and test assertions.

    Returns:
        JSON string of a Postman collection template.
    """
    import json

    template = {
        "info": {
            "name": "QE Agent Generated Tests",
            "_postman_id": "00000000-0000-0000-0000-000000000000",
            "schema": "https://schema.getpostman.com/json/collection/v2.1.0/collection.json",
        },
        "variable": [
            {"key": "base_url", "value": "{{BASE_URL}}", "type": "string"},
            {"key": "auth_token", "value": "{{AUTH_TOKEN}}", "type": "string"},
        ],
        "item": [
            {
                "name": "Happy Path — POST /api/v1/resource",
                "event": [
                    {
                        "listen": "test",
                        "script": {
                            "exec": [
                                "pm.test('Status is 201', () => pm.response.to.have.status(201));",
                                "pm.test('Has id in response', () => {",
                                "    const body = pm.response.json();",
                                "    pm.expect(body).to.have.property('id');",
                                "});",
                            ],
                            "type": "text/javascript",
                        },
                    }
                ],
                "request": {
                    "method": "POST",
                    "header": [
                        {"key": "Content-Type", "value": "application/json"},
                        {"key": "Authorization", "value": "Bearer {{auth_token}}"},
                    ],
                    "body": {
                        "mode": "raw",
                        "raw": '{"key": "value"}',
                        "options": {"raw": {"language": "json"}},
                    },
                    "url": {"raw": "{{base_url}}/api/v1/resource", "host": ["{{base_url}}"]},
                },
            }
        ],
    }
    return json.dumps(template, indent=2)
