from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

spark = SparkSession.builder.appName("CovidData").getOrCreate()

df = spark.read.option("header", "true").option("inferSchema", "true").csv("covid-data.csv")

# 1
task1 = (df
    .filter(F.col("date") == "2020-03-31")
    .filter(F.col("total_cases_per_million").isNotNull())
    .select(
        "iso_code",
        "location",
        (F.col("total_cases_per_million") / 10000).alias("percent_infected")  
    )
    .orderBy(F.desc("percent_infected"))
    .limit(15)
    .select("iso_code", F.col("location").alias("страна"), F.round("percent_infected", 2).alias("процент_переболевших"))
)

print("1. 15 стран с наибольшим процентом переболевших на 31 марта 2020:")
task1.show(15, truncate=False)

# 2
task2 = (df
    .filter((F.col("date") >= "2021-03-25") & (F.col("date") <= "2021-03-31"))
    .filter(F.col("new_cases").isNotNull())
    .groupBy("location")
    .agg(F.max("new_cases").alias("max_new_cases"))
    .orderBy(F.desc("max_new_cases"))
    .limit(10)
    .select(F.lit("2021-03-25 to 2021-03-31").alias("период"), 
            F.col("location").alias("страна"), 
            F.col("max_new_cases").alias("макс_новых_случаев"))
)

print("\n2. Top 10 стран с максимальным зафиксированным кол-вом новых случаев за последнюю неделю марта 2021:")
task2.show(10, truncate=False)

# 3
russia_window = Window.partitionBy().orderBy("date")

task3 = (df
    .filter(F.col("location") == "Russia")
    .filter((F.col("date") >= "2021-03-25") & (F.col("date") <= "2021-03-31"))
    .filter(F.col("new_cases").isNotNull())
    .select(
        "date",
        "new_cases"
    )
    .withColumn("new_cases_yesterday", F.lag("new_cases", 1).over(russia_window))
    .filter(F.col("new_cases_yesterday").isNotNull())
    .withColumn("delta", F.col("new_cases") - F.col("new_cases_yesterday"))
    .select(
        F.date_format("date", "yyyy-MM-dd").alias("дата"),
        F.col("new_cases_yesterday").alias("новых_случаев_вчера"),
        F.col("new_cases").alias("новых_случаев_сегодня"),
        F.col("delta").alias("дельта")
    )
    .orderBy("дата")
)

print("\n3. Изменение случаев относительно предыдущего дня в России за последнюю неделю марта 2021:")
task3.show(7, truncate=False)

# Сохраняем 
task1.write.mode("overwrite").csv("task1_results")
task2.write.mode("overwrite").csv("task2_results")
task3.write.mode("overwrite").csv("task3_results")

spark.stop()