from __future__ import annotations

import json

import httpx


class ApiError(RuntimeError):
    """A user-readable error from the backend or transport."""


class AfterSalesAPIClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        timeout: float = 180.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._transport = transport

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict | None = None,
        timeout: float | None = None,
    ) -> dict:
        timeout_value = self.timeout if timeout is None else timeout
        try:
            with httpx.Client(
                base_url=self.base_url,
                timeout=timeout_value,
                transport=self._transport,
            ) as client:
                response = client.request(method, path, json=json_body)
        except httpx.TimeoutException as exc:
            raise ApiError("请求后端超时，请稍后重试。") from exc
        except httpx.HTTPError as exc:
            raise ApiError(
                f"无法连接后端 {self.base_url}，请确认 uvicorn 已启动。"
            ) from exc

        if response.status_code >= 400:
            detail = self._error_detail(response)
            raise ApiError(f"后端返回 {response.status_code}：{detail}")

        try:
            return response.json()
        except ValueError as exc:
            raise ApiError("后端返回了无效的 JSON。") from exc

    @staticmethod
    def _error_detail(response: httpx.Response) -> str:
        try:
            body = response.json()
        except ValueError:
            return (response.text or "(无错误详情)")[:300]
        if isinstance(body, dict) and "detail" in body:
            detail = body["detail"]
            if isinstance(detail, str):
                return detail
            return json.dumps(detail, ensure_ascii=False)
        return json.dumps(body, ensure_ascii=False)[:300]

    def health(self) -> dict:
        return self._request("GET", "/health", timeout=min(self.timeout, 5.0))

    def chat(self, session_id: str, message: str) -> dict:
        return self._request(
            "POST",
            "/agent/chat",
            json_body={"session_id": session_id, "message": message},
        )

    def confirm(self, session_id: str, action_id: str, approve: bool) -> dict:
        return self._request(
            "POST",
            "/agent/confirm",
            json_body={
                "session_id": session_id,
                "action_id": action_id,
                "approve": approve,
            },
        )

    def get_trace(self, trace_id: str) -> dict:
        return self._request(
            "GET",
            f"/traces/{trace_id}",
            timeout=min(self.timeout, 15.0),
        )
