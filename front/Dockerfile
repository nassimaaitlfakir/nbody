FROM node:22 AS build

WORKDIR /app

COPY package.json package-lock.json ./
RUN npm ci

FROM nginx:alpine
COPY --from=build /app/dist /usr/share/nginx/html
