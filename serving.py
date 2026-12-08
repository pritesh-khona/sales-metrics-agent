from __future__ import annotations

import uuid
from collections.abc import Generator

from mlflow.models import set_model
from mlflow.pyfunc import ResponsesAgent
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
    to_chat_completions_input,
)

from sales_agent import build_agent


class SalesMetricsResponsesAgent(ResponsesAgent):
    def __init__(self) -> None:
        self.agent = build_agent()

    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        messages = to_chat_completions_input(
            [item.model_dump() for item in request.input]
        )
        result = self.agent.invoke({"messages": messages})
        answer = next(
            (
                message.content
                for message in reversed(result["messages"])
                if getattr(message, "type", None) == "ai" and message.content
            ),
            None,
        )
        if answer is None:
            raise RuntimeError("The agent completed without a text response.")
        return ResponsesAgentResponse(
            output=[self.create_text_output_item(text=str(answer), id=f"msg_{uuid.uuid4()}")]
        )

    def predict_stream(
        self, request: ResponsesAgentRequest
    ) -> Generator[ResponsesAgentStreamEvent, None, None]:
        response = self.predict(request)
        for item in response.output:
            yield ResponsesAgentStreamEvent(
                type="response.output_item.done", item=item
            )


set_model(SalesMetricsResponsesAgent())
