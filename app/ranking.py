"""How two rankings become one, and which companies a question names. No index needed."""

import re

# Reciprocal rank fusion: a chunk collects 1 / (60 + rank) from each search. 60 is
# the constant from the paper (Cormack et al., 2009) and was not tuned here.
RRF_K = 60

# Names a company goes by in a question, where the index key is not one of them.
ALIASES = {
    "Merck": ["Merck KGaA"], "Mercedes": ["Mercedes-Benz"], "MunichRe": ["Munich Re"],
    "SiemensEnergy": ["Siemens Energy"], "VW": ["Volkswagen"],
}


def named_companies(query: str, companies: list[str]) -> list[str]:
    """Companies the question mentions, in that order. Longer names first, so
    "Siemens Energy" is not also read as "Siemens"."""
    names = sorted(((n, c) for c in companies for n in [c, *ALIASES.get(c, [])]), key=lambda x: -len(x[0]))
    owner = {n.lower(): c for n, c in names}
    if not owner:
        return []
    pattern = r"\b(" + "|".join(re.escape(n) for n, _ in names) + r")\b"
    return list(dict.fromkeys(owner[m.lower()] for m in re.findall(pattern, query, re.I)))


def fuse(semantic: list[str], keyword: list[str], n: int) -> list[str]:
    """Combine two rankings by rank. The first hit of each search is always kept:
    the sum favours chunks that both searches find, and a chunk that only one of
    them finds, but ranks first, would otherwise lose to 32nd place in both."""
    fused: dict[str, float] = {}
    for ranking in (semantic, keyword):
        for rank, id_ in enumerate(ranking):
            fused[id_] = fused.get(id_, 0.0) + 1 / (RRF_K + rank)
    order = sorted(fused, key=fused.__getitem__, reverse=True)
    first = {ranking[0] for ranking in (semantic, keyword) if ranking}
    kept = set(order[:n]) | first
    spare = [i for i in reversed(order) if i in kept and i not in first]
    kept -= set(spare[:max(0, len(kept) - n)])
    return [i for i in order if i in kept][:n]
