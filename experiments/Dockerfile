FROM debian:bookworm-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends g++ make libssl-dev python3 && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY src/ src/
COPY Makefile .
RUN make
FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends libssl3 && rm -rf /var/lib/apt/lists/*
COPY --from=build /src/build/siliconforge /usr/local/bin/siliconforge
COPY web/assets/har.sf /opt/siliconforge/har.sf
USER 65534:65534
ENTRYPOINT ["/usr/local/bin/siliconforge"]
