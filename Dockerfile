FROM python:3.10-slim-bookworm

# Cài đặt OpenJDK 17 (tương thích hoàn hảo với PySpark 3.5.1)
RUN apt-get update && apt-get install -y --no-install-recommends \
    openjdk-17-jre-headless \
    curl \
    procps \
    && rm -rf /var/lib/apt/lists/*

ENV JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
ENV PATH="${JAVA_HOME}/bin:${PATH}"
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Tải trước gói tích hợp Kafka cho Spark 3.5.1 vào cache
RUN python -c "from pyspark.sql import SparkSession; \
    spark = SparkSession.builder.master('local[1]') \
    .config('spark.jars.packages', 'org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1') \
    .getOrCreate(); spark.stop()"

COPY . .

EXPOSE 8501