#!/usr/bin/env bash
# Download the NIST publications this project indexes (U.S. government works)
# and check them against the hashes the committed chunks were built from.
set -euo pipefail
cd "$(dirname "$0")/../data/raw"
while read -r sha path; do
  f="$(basename "$path")"
  curl -sfL -o "$f" "https://nvlpubs.nist.gov/nistpubs/$path"
  echo "$sha  $f" | sha256sum -c --quiet - && echo "fetched $f"
done <<'EOF'
ccfce7510a1267933f912d023306c6e7d485f21be63d271108b61aad6139127e SpecialPublications/NIST.SP.800-63b.pdf
d9ab89576b5ae2cfb3ba37781110788dea27a85a5079496dbfc1a79834670afd SpecialPublications/NIST.SP.800-63B-4.pdf
0f3ca796610ab024cbc3484cbd6799e19b4d9159d3634972a2a76af83f15fb92 CSWP/NIST.CSWP.04162018.pdf
3c31f46fee98cac0c4323453e5109291a213b4de7fef8c058af9bf67f717433c CSWP/NIST.CSWP.29.pdf
7576edb531d9848825814ee88e28b1795d3a84b435b4b797d3670eafdc4a89f1 ai/NIST.AI.100-1.pdf
6e73620ab6b64e90ef2c04bf0e0d6246185a2f4b1b13cab0df494496cff89b6a ai/NIST.AI.600-1.pdf
EOF
