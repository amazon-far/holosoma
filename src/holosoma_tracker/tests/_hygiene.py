"""Leak patterns shared by the release scans: forbidden token hashes, forbidden patterns and the matcher.

Single-word names are matched by the sha256 of each lower-case token (and of each pair of adjacent tokens), so this file
does not spell them out.
"""

from __future__ import annotations

import hashlib
import itertools
import re

# sha256 of forbidden lower-case tokens and adjacent token pairs: internal user, host, project and tool names and
# internal run ids. The evaluation kit's scan adds the experiment tracker's name, which the release documents name for
# its logger.
FORBIDDEN_TOKEN_SHA256 = frozenset(
    {
        "06edcc7db2b16278bcb653ee69c089eaf700109f86ea20cebc34b4b0c227cc10",
        "091cad8ce9847b371e5ccd8f1caf9699b15f1703da2947ce57c4c36e97e0d2f8",
        "0c8cda33375347a7196641a54475083992c96c3a77206535ed8486285fafe36f",
        "23d7702598ff12e4d46a08862cff774c932950988e12646c9fd1e21d93c0ec22",
        "26d2bd7f2923658ab5c28d6208104c5d200f769bf4297a9d1e85720a3da997fe",
        "2ed88ed25a0eab6d2382a400f9b5bf4965633bbc448a0ffdd2aa02487b88d140",
        "3730cb5c67e7d2658012d2300f1cbd9790d73422e0ed5169f5233ec8cd2a9954",
        "4c36a8cca4fca2644e9af5421d9ae1111c8d1f5b559d4335db4a7a60236e0c81",
        "50a63bf3be2c2db502cce2b92e80145cec55c1add312880b880b448bd6f8fcc1",
        "592a4bdd72062aad1b8e89c3c4e8ced8208c602e23aa2bf9b5062439c3d36fc8",
        "7d9f67b436b333bb332622c182d9761771c06be7716e38e78aaca02e8affaea6",
        "881b33081f8e38a0e1005d3bdf667dbc4fca3bb584ae55e2221e4e23386120f4",
        "8b366eec32156ddca927fa789bbede98276447c33e58121964caffbc18c3ab38",
        "9ea2483b344bb5c59f34a4b43ef6bc9d5ac9bd4e0370e4b1b90a1a416b0b28cd",
        "a2e2aa5393676f485d63ba7ae98df7f4a96348bffec378367197e920df8e78fa",
        "b7a1a08fc8f42505e8cc1c2c041a3cb69fea9f0798ba4d05d16851a14b589c5a",
        "c360e481c39e8bc29d823cca0ce5f206010d30e2c344a12de3162f69059e73cd",
        "c5c3b9746e6847c76a8999849bf9144e6e37bd5a5ec00c7959394c222203ed8a",
        "ca96a002df6879ebd460ed6a53ca4473b476a3aa20a27439420335a92cb39a41",
        "cddd67830982a78cc83998c15c13e49e1cb6bea286c4507cb5510d9c6aba4ec3",
        "d412b5ead49a582083e6303f00d1985b915b5ad5947d4977dc6d0615ec1aaeea",
        "dbf7153e6a20a4fa220c56188e1b2c6e1f4b9b4bc50517ce953c26b983a85b94",
        "dc187c0628894076f8aa797783c304386b7c709c73b80ef77e186e371bbb76ef",
        "f37c1bc6fb6754ddf371e1ce476a0c75b6aad31b645b825760eaacfc37eb82d3",
        "7957bdf8ea97bea330a7e03361617f09d58f59a9db836ecac295571e45a6314e",
        "9361c554d73691878395b416ff6c103be01903c284287fb4818b318fafbb5b80",
        "4769fc1ec72c2604966dd8da72da447b4974b14735127cf1e932afec03a2d515",
        "7c15113073acf9725e8bfef69c4f4e31d24e2dde77a1efa715bfe919deecde78",
        "eae01fd4e29c1555ad1dee08f614c115a8c5fdde004a94ee0649eb8f561964f8",
        "1c8c1d2de4bdd5e620ec6755950ca9a0b02981461a7284938db44e1b1ce9336f",
        "2e758d08ea614910271736122bd28065c3be75fc9822eb0221f57e3ad0f3a2cd",
        "38d96a003fc4d6541ca202d09c0b6736ebbeb07915825ad315f15068c7b8fb43",
        "0fc93195a445d5f307eb0ebcf876d79539ccaabce0bc75c058e795e5415846a9",
    }
)
# Internal run codes (a letter code and a number, not a linter code after "noqa:"), internal object-store URIs, the
# experiment tracker's internal host, local home directories and dated review notes.
FORBIDDEN_PATTERN = re.compile(
    "|".join(
        (
            r"(?<!noqa: )\bD\d{2,3}\b",
            r"\bGE\d{2}\b",
            "s3" + ":/" + "/far-",
            "wandb" + r"\.io",
            "/" + "Users/",
            "/" + "home/[a-z]",
            r"\b" + "US" + r"ER \d{1,2}-\d{2}\b",
        )
    )
)


def forbidden_hits(text: str, token_sha256: frozenset[str] = FORBIDDEN_TOKEN_SHA256) -> list[str]:
    """Forbidden patterns in ``text`` and its tokens (or token pairs) whose sha256 is in ``token_sha256``."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    grams = {*tokens, *(f"{a} {b}" for a, b in itertools.pairwise(tokens))}
    found = [gram for gram in grams if hashlib.sha256(gram.encode()).hexdigest() in token_sha256]
    return FORBIDDEN_PATTERN.findall(text) + found
