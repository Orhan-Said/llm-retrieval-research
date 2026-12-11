# Postgres 17 with pgvector, the image the storage benchmark already uses, plus
# pg_textsearch (BM25) from the Debian package in Tiger Data's v1.6.1 release.
# The package is not in this repository: scripts/fetch_next.sh downloads it into
# data/raw/pg_textsearch and checks its SHA-256 before this image is built.
FROM pgvector/pgvector:1.0.0-pg17
COPY pg-textsearch-postgresql-17_1.6.1-1_arm64.deb /tmp/pg_textsearch.deb
RUN dpkg -i /tmp/pg_textsearch.deb && rm /tmp/pg_textsearch.deb
