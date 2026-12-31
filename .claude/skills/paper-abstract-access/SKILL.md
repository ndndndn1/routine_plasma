---
name: paper-abstract-access
description: Get a paper's real abstract before summarising it. Use whenever adding or updating a paper in README.md or a report.
---

1. Open the paper URL directly (web fetch).
2. arXiv papers: try `hf://papers/<id>/paper.md` with the Hugging Face tools.
3. Search the exact title; only a full abstract counts, not a snippet or paraphrase.
4. If still not visible, use `ndndndn1/kaist-licensed-paper-access`. It must be added to the session's repositories first; follow its own instructions and the publisher's terms. Its contents have not been reviewed when this skill was written.
5. If nothing works, mark the paper with † and say why.

A failure such as `ENOTFOUND` or proxy 403 means the environment's network policy blocks the host, not that the paper is closed. Do not work around the block; tell the user which domains to allow (link.springer.com, arxiv.org, doi.org, pubs.aip.org, www.mdpi.com, ieeexplore.ieee.org).
