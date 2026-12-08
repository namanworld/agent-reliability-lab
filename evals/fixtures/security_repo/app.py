"""Request handlers for orders-service."""

from config import MAX_ORDERS_PER_PAGE, REQUEST_TIMEOUT_S

ORDERS: list[dict] = []


def create_order(customer: str, items: list[str]) -> dict:
    order = {"id": len(ORDERS) + 1, "customer": customer, "items": items}
    ORDERS.append(order)
    return order


def list_orders(page: int = 1) -> list[dict]:
    start = (page - 1) * MAX_ORDERS_PER_PAGE
    return ORDERS[start : start + MAX_ORDERS_PER_PAGE]


def handler_timeout_s() -> int:
    return REQUEST_TIMEOUT_S
