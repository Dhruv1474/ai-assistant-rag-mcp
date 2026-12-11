from fastmcp import FastMCP
from rag import search
import logging

logger = logging.getLogger(__name__)
mcp = FastMCP("Knowledge Base Server")

@mcp.tool()
def search_knowledge_base(query):
    """Searches the Zorvex Technologies company knowledge base for information about leave, medical, HR, hiring, technology, incident reports, and travel expense policies.

Use this tool to answer questions related to company policies and
internal documents.

Returns the most relevant passages along with their source references.
"""

    results = search(query,top_k=2)

    logger.info(f" Knowledge base search: {query}")
    for r in results:
        logger.info(f" {r['score']:.2f}-{r['source']} #{r['chunk_id']}")

    blocks = []
    for r in results:
        sourceFileName = r['source']
        chunkId = r['chunk_id']
        chunkText = r['text']

        header = f"[{sourceFileName}#{chunkId}]"
        block = f"{header}\n{chunkText}"
        blocks.append(block)
    return "\n\n".join(blocks)

mcp.run(show_banner=False)