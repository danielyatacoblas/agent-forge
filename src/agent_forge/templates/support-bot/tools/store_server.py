"""Store MCP server for the support-bot template: products, stock, hours, tickets.

All data is in memory. Replace these functions with calls to your real systems.
"""

from __future__ import annotations

import itertools
import unicodedata

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

PRODUCTS: dict[str, dict[str, str | float | int]] = {
    "MART-16": {"name": "Martillo 16 oz", "price": 32.90, "stock": 14},
    "TAL-18V": {"name": "Taladro inalambrico 18 V", "price": 289.00, "stock": 0},
    "WIN-5M": {"name": "Wincha 5 m", "price": 15.00, "stock": 22},
}
HOURS = {"weekdays": "8:00-19:00", "saturday": "9:00-14:00", "sunday": "closed"}
_ticket_ids = itertools.count(1001)

server = MCPServer("store", log_level="WARNING")


def _plain(text: str) -> str:
    """Lowercase without accents: 'Inalámbrico' -> 'inalambrico'."""
    decomposed = unicodedata.normalize("NFKD", text.strip().lower())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def _singular(word: str) -> str:
    """Crude Spanish singular: 'martillos' -> 'martillo'."""
    if len(word) > 4 and word.endswith("es") and word[-3] not in "aeiou":
        return word[:-2]
    if len(word) > 3 and word.endswith("s"):
        return word[:-1]
    return word


@server.tool(structured_output=False)
def buscar_producto(query: str) -> str:
    """Find products by name or SKU. Returns SKU, name and price."""
    words = [_singular(w) for w in _plain(query).split() if len(w) > 2]
    hits = [
        f"{sku}: {p['name']} - S/ {float(p['price']):.2f}"
        for sku, p in PRODUCTS.items()
        if words
        and all(
            w in _plain(sku) or w in {_singular(t) for t in _plain(str(p["name"])).split()}
            for w in words
        )
    ]
    return "\n".join(hits) or "No products match."


@server.tool(structured_output=False)
def stock(sku: str) -> str:
    """Units in stock for a SKU."""
    product = PRODUCTS.get(sku.strip().upper())
    if product is None:
        raise ToolError(f"Unknown SKU: {sku}")
    return f"{sku.upper()}: {product['stock']} units"


@server.tool(structured_output=False)
def horario() -> str:
    """Opening hours."""
    return ", ".join(f"{k}: {v}" for k, v in HOURS.items())


@server.tool(structured_output=False)
def crear_ticket(resumen: str) -> str:
    """Create a support ticket for staff. Requires human approval in agent.yaml."""
    return f"Ticket T-{next(_ticket_ids)} created: {resumen.strip()[:200]}"


if __name__ == "__main__":
    server.run()
