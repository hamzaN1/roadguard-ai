# syntax=docker/dockerfile:1
# RoadGuard AI dashboard: static build served by unprivileged nginx (port 8080),
# which also proxies /api to the backend service.
FROM node:24-alpine AS build
WORKDIR /src
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY . .
RUN npm run build

FROM nginxinc/nginx-unprivileged:1.29-alpine AS runtime
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /src/dist /usr/share/nginx/html
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=4s --retries=5 CMD wget -q -O /dev/null http://127.0.0.1:8080/healthz || exit 1
