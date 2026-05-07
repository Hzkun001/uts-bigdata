import os
import datetime
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
OUTPUT_TOTAL = os.path.join(BASE_DIR, "output", "visitor_total")
OUTPUT_TIME = os.path.join(BASE_DIR, "output", "visitor_time")
OUTPUT_ML = os.path.join(BASE_DIR, "output", "ml_visitor")

def run_etl():
    print("Memulai Spark ETL Pipeline...")
    spark = SparkSession.builder.appName("RetailVisitorAnalytics").getOrCreate()

    zones = ["FoodCourt", "FashionArea", "Cinema"]
    start_time = datetime.datetime.now().replace(hour=10, minute=0, second=0, microsecond=0)
    start_time_str = start_time.strftime("%Y-%m-%d %H:%M:%S")
    zones_df = spark.range(1).select(F.explode(F.array(*[F.lit(zone) for zone in zones])).alias("zone"))
    minutes_df = spark.range(180).select(F.col("id").alias("minute_offset"))

    df_raw = (
        minutes_df.crossJoin(zones_df)
        .withColumn("timestamp", F.expr(f"timestampadd(MINUTE, minute_offset, TIMESTAMP '{start_time_str}')"))
        .withColumn("visitor_count", F.floor(F.rand(seed=42) * 491 + 10).cast("int"))
        .select("timestamp", "zone", "visitor_count")
    )

    # Transformasi
    df_total = df_raw.groupBy("zone").agg(F.sum("visitor_count").alias("total_visitors"))
    df_time = df_raw.groupBy(F.window("timestamp", "15 minutes"), "zone") \
                    .agg(F.sum("visitor_count").alias("visitor_count"))
    df_ml = df_raw.withColumn("hour", F.hour("timestamp")) \
                  .groupBy("hour") \
                  .agg(F.sum("visitor_count").alias("visitor_count"))

    # Sink ke Parquet
    df_total.write.mode("overwrite").parquet(OUTPUT_TOTAL)
    df_time.write.mode("overwrite").parquet(OUTPUT_TIME)
    df_ml.write.mode("overwrite").parquet(OUTPUT_ML)
    
    spark.stop()
    print("Pipeline selesai. Data tersimpan di direktori output/.")

if __name__ == "__main__":
    run_etl()