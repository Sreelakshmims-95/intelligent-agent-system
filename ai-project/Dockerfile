FROM eclipse-temurin:21-jre-alpine

WORKDIR /app

# ✅ Gradle output folder
COPY build/libs/*.jar app.jar

EXPOSE 8080

ENTRYPOINT ["java", "-jar", "/app/app.jar"]
