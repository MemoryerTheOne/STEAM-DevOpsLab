FROM node:20-alpine AS build
WORKDIR /ui
COPY package*.json ./
RUN npm ci --no-audit --no-fund
COPY . .
RUN npm run build
FROM nginx:stable-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /ui/dist/steam-dashboard/browser/ /usr/share/nginx/html/
