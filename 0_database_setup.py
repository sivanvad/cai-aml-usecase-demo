import os

from pyspark.sql import Row, SparkSession
from pyspark.sql import functions as F
import cml.data_v1 as cmldata

STANDARD_COUNTRIES = ["US", "UK", "CA", "AU", "DE", "FR", "JP"]
HIGH_RISK_COUNTRIES = ["PA", "KY", "BS", "CY", "VG"]
TX_TYPES = [
    "Cash Deposit",
    "Cash Withdrawal",
    "Domestic Wire",
    "International Wire",
    "ACH Transfer",
    "P2P Payment",
    "Crypto Purchase",
]
TX_WEIGHTS = [0.15, 0.10, 0.15, 0.10, 0.30, 0.15, 0.05]
INDIVIDUAL_SEGMENTS = ["Professional Services", "Retail", "Unemployed"]
INDIVIDUAL_WEIGHTS = [0.6, 0.3, 0.1]
CORPORATE_SEGMENTS = ["Retail", "Real Estate", "Crypto/MSB", "Manufacturing"]
CORPORATE_WEIGHTS = [0.4, 0.3, 0.1, 0.2]
DATABASE = os.getenv("AML_DATABASE", "aml_demo_db")

CONNECTION_NAME = os.getenv("CONNECTION_NAME", "psanz-az-dl")
ADLS_SA = os.getenv("ADLS_SA", "")
ADLS_CONT = os.getenv("ADLS_CONT", "aml")
DL_LOCATION = f"abfss://{ADLS_CONT}@{ADLS_SA}.dfs.core.windows.net/data"

# Hidden money-laundering behaviour. These customers have no sanctions or PEP
# flag, so the rules engine cannot see them. They can be found only through
# their transactions and shared IPs, which is what the ML engine is for.
HIDDEN_RISK_RATE = 0.04
HIDDEN_RISK_LOGIT_BOOST = 3.5
TYPOLOGIES = ["structuring", "crypto", "wire"]
TYPOLOGY_WEIGHTS = [0.4, 0.3, 0.3]
TYPOLOGY_TX_SHARE = 0.65  # share of a hidden-risk customer's transactions that follow the typology
RING_RATE = 0.6  # share of hidden-risk customers who log in from the shared ring IPs
RING_IPS = ["192.168.1.50", "10.0.0.99"]
PUBLIC_WIFI_IPS = ["203.0.113.10", "203.0.113.20", "203.0.113.30"]
PUBLIC_WIFI_RATE_PCT = 0.5  # percent of ordinary logins from a shared public Wi-Fi IP

# Unstructured notes (document_type, text) for stage 3 enrichment to read.
TYPOLOGY_NOTE_RATE = 0.7  # share of hidden-risk customers with a note about their behaviour
RING_NOTE_RATE = 0.5  # share of IP-ring members with a fraud-operations note
BENIGN_NOTE_RATE = 0.03  # share of ordinary customers with a routine note
TYPOLOGY_NOTES = {
    "structuring": [
        ("Branch_Memo", "Customer made several cash deposits just under 10,000 at different branches on the same day. Declined to state the source of funds."),
        ("Branch_Memo", "Teller noted the customer asked how much cash can be deposited before a report is filed."),
    ],
    "crypto": [
        ("KYC_Review", "Incoming funds are converted to crypto within hours and sent to external wallets. Stated purpose: 'personal investment'."),
        ("KYC_Review", "Customer receives many small transfers from unrelated individuals, then buys crypto with the combined balance."),
    ],
    "wire": [
        ("SWIFT_Note", "Urgent wire transfer. Purpose vague: 'Management fees'. Routing through three intermediary shell banks."),
        ("SWIFT_Note", "Outgoing wire to a newly incorporated company in a high-risk jurisdiction. Invoices are round amounts with no goods described."),
    ],
}
RING_NOTES = [
    ("Fraud_Ops_Alert", "Online banking logins for this account come from a device and IP address also used by several unrelated customers."),
]
BENIGN_NOTES = [
    ("SWIFT_Note", "Payment for consulting services. Beneficiary located in standard jurisdiction. Invoice attached."),
    ("Corp_Registry", "Ultimate Beneficial Owner (UBO) clearly identified as local retail operator. Transparent structure."),
    ("KYC_Review", "Customer provided payslips and tax returns that match declared income. No concerns."),
]

# Transaction activity levels.
CORPORATE_TX_MULTIPLIER = 3.0
HIDDEN_RISK_TX_MULTIPLIER = 2.0
CORPORATE_AMOUNT_MULTIPLIER = 3.0
MAX_TX_PER_CUSTOMER = 9999
SYNTHETIC_INVESTIGATORS = 8  # distinct investigator IDs on the historical feedback rows

CUSTOMER_COLUMNS = [
    "customer_id",
    "entity_type",
    "industry_segment",
    "age_years",
    "country_of_residence",
    "account_age_months",
    "onboarding_channel",
    "declared_annual_income",
    "cash_intensive_business",
    "pep_status",
    "sanctions_hit",
    "occupation_risk",
    "historic_risk",
]


def env_int(name: str, default: int) -> int:
    try:
        return max(1, int(os.getenv(name, str(default))))
    except ValueError:
        return default


def weighted_choice(values, weights, seed):
    random_value = F.rand(seed)
    threshold = 0.0
    expression = None
    for value, weight in zip(values[:-1], weights[:-1]):
        threshold += weight
        choice = F.when(random_value < threshold, F.lit(value))
        expression = choice if expression is None else expression.when(random_value < threshold, F.lit(value))
    return expression.otherwise(F.lit(values[-1]))


def random_array_value(values, seed):
    index = (F.floor(F.rand(seed) * len(values)) + 1).cast("int")
    return F.element_at(F.array(*[F.lit(value) for value in values]), index)


def build_customer_df(spark, count, seed):
    """Build customers, keeping the internal id, hidden_typology and ip_ring columns.

    The internal columns drive transaction and network generation. They are
    dropped before the customers table is written.
    """
    customers = spark.range(1, count + 1).withColumn(
        "entity_type",
        weighted_choice(["Individual", "Corporate"], [0.85, 0.15], seed),
    )
    customers = customers.withColumn(
        "age_years",
        F.when(
            F.col("entity_type") == "Individual",
            F.floor(F.rand(seed + 1) * 68 + 18),
        ).otherwise(F.floor(F.rand(seed + 2) * 30 + 1)),
    )
    customers = customers.withColumn(
        "country_of_residence",
        F.when(F.rand(seed + 3) < 0.05, random_array_value(HIGH_RISK_COUNTRIES, seed + 4))
        .otherwise(random_array_value(STANDARD_COUNTRIES, seed + 5)),
    )
    customers = customers.withColumn(
        "onboarding_channel",
        weighted_choice(
            ["In-Branch", "Digital-KYC", "Third-Party-Broker"],
            [0.4, 0.5, 0.1],
            seed + 6,
        ),
    )
    customers = customers.withColumn(
        "industry_segment",
        F.when(
            F.col("entity_type") == "Individual",
            weighted_choice(INDIVIDUAL_SEGMENTS, INDIVIDUAL_WEIGHTS, seed + 7),
        ).otherwise(weighted_choice(CORPORATE_SEGMENTS, CORPORATE_WEIGHTS, seed + 8)),
    )
    customers = customers.withColumn(
        "declared_annual_income",
        F.round(
            F.when(
                F.col("entity_type") == "Individual",
                30000 + F.rand(seed + 9) * 220000,
            ).otherwise(100000 + F.rand(seed + 10) * 9900000),
            2,
        ),
    )
    customers = customers.withColumn(
        "cash_intensive_business",
        F.when((F.col("entity_type") == "Corporate") & (F.rand(seed + 11) < 0.3), 1).otherwise(0),
    ).withColumn("pep_status", weighted_choice([0, 1, 2], [0.95, 0.04, 0.01], seed + 12))
    customers = customers.withColumn(
        "sanctions_hit",
        F.when(F.rand(seed + 13) < 0.005, 1).otherwise(0),
    ).withColumn("account_age_months", F.floor(F.rand(seed + 14) * 120 + 1))
    customers = customers.withColumn(
        "occupation_risk",
        F.floor(F.rand(seed + 15) * 5 + 1),
    )

    # Plant hidden-risk customers among those the rules engine will not flag.
    invisible_to_rules = (F.col("sanctions_hit") == 0) & (F.col("pep_status") == 0)
    customers = customers.withColumn(
        "hidden_typology",
        F.when(
            invisible_to_rules & (F.rand(seed + 17) < HIDDEN_RISK_RATE),
            weighted_choice(TYPOLOGIES, TYPOLOGY_WEIGHTS, seed + 18),
        ),
    )
    customers = customers.withColumn(
        "ip_ring",
        F.when(
            F.col("hidden_typology").isNotNull() & (F.rand(seed + 19) < RING_RATE),
            random_array_value(RING_IPS, seed + 20),
        ),
    )

    risk_logit = (
        F.lit(-3.5)
        + F.col("sanctions_hit") * 4.0
        + F.when(F.col("pep_status") == 2, 2.6).otherwise(0.0)
        + F.when(F.col("pep_status") == 1, 0.8).otherwise(0.0)
        + F.when(F.col("country_of_residence").isin(HIGH_RISK_COUNTRIES), 1.0).otherwise(0.0)
        + (F.col("occupation_risk") - 1) * 0.22
        + F.col("cash_intensive_business") * 0.45
        + F.when(F.col("industry_segment") == "Crypto/MSB", 0.65).otherwise(0.0)
        + F.when(F.col("onboarding_channel") == "Third-Party-Broker", 0.25).otherwise(0.0)
        + F.when(F.col("hidden_typology").isNotNull(), HIDDEN_RISK_LOGIT_BOOST).otherwise(0.0)
    )
    latent_risk_propensity = 1.0 / (1.0 + F.exp(-risk_logit))
    medium_probability = (1.0 - latent_risk_propensity) * (0.35 + 0.25 * latent_risk_propensity)
    label_draw = F.rand(seed + 16)
    customers = customers.withColumn(
        "historic_risk",
        F.when(label_draw < latent_risk_propensity, "High")
        .when(label_draw < latent_risk_propensity + medium_probability, "Medium")
        .otherwise("Low"),
    )

    return customers.withColumn("customer_id", F.format_string("C%05d", "id")).select(
        "id", *CUSTOMER_COLUMNS, "hidden_typology", "ip_ring"
    )


def build_transaction_df(customers, avg_per_customer, seed):
    """Give each customer a number of transactions based on their activity level, then generate them.

    Companies trade more than individuals, and hidden-risk customers trade more
    than both. Most of a hidden-risk customer's transactions follow their
    typology, and the rest look ordinary.
    """
    is_corporate = F.col("entity_type") == "Corporate"
    typology = F.col("hidden_typology")
    corporate_share = 0.15
    individual_mean = avg_per_customer / ((1 - corporate_share) + corporate_share * CORPORATE_TX_MULTIPLIER)

    mean_tx = (
        F.lit(individual_mean)
        * F.when(is_corporate, CORPORATE_TX_MULTIPLIER).otherwise(1.0)
        * F.when(typology.isNotNull(), HIDDEN_RISK_TX_MULTIPLIER).otherwise(1.0)
    )
    # 1 + exponential draw: every customer has at least one transaction, with a long tail of heavy users.
    tx_count = F.least(
        F.lit(MAX_TX_PER_CUSTOMER),
        (F.lit(1) + F.floor(-F.greatest(mean_tx - 1, F.lit(0.0)) * F.log(1 - F.rand(seed)))).cast("int"),
    )
    transactions = customers.select(
        "id",
        "customer_id",
        "entity_type",
        "cash_intensive_business",
        "hidden_typology",
        F.explode(F.sequence(F.lit(1), tx_count)).alias("seq"),
    )

    transactions = transactions.withColumn(
        "is_typology",
        typology.isNotNull() & (F.rand(seed + 1) < TYPOLOGY_TX_SHARE),
    )
    is_typology = F.col("is_typology")
    legit_business_cash = (F.col("cash_intensive_business") == 1) & (F.rand(seed + 2) < 0.3)
    transactions = transactions.withColumn(
        "transaction_type",
        F.when(is_typology & (typology == "structuring"), F.lit("Cash Deposit"))
        .when(is_typology & (typology == "crypto"), F.lit("Crypto Purchase"))
        .when(is_typology & (typology == "wire"), F.lit("International Wire"))
        .when(legit_business_cash, F.lit("Cash Deposit"))
        .otherwise(weighted_choice(TX_TYPES, TX_WEIGHTS, seed + 3)),
    )

    tx_type = F.col("transaction_type")
    is_cash = tx_type.isin("Cash Deposit", "Cash Withdrawal")
    scale = F.when(is_corporate, CORPORATE_AMOUNT_MULTIPLIER).otherwise(1.0)
    amount = (
        # Typology amounts: just-under-threshold cash, large crypto, large cross-border wires.
        F.when(is_typology & (typology == "structuring"), 8000 + F.rand(seed + 4) * 1990)
        .when(is_typology & (typology == "crypto"), 5000 + F.rand(seed + 5) * 20000)
        .when(is_typology & (typology == "wire"), 20000 + F.rand(seed + 6) * 130000)
        # Ordinary amounts.
        .when(is_cash & (F.col("cash_intensive_business") == 1), 500 + F.rand(seed + 7) * 14500)
        .when(is_cash, 50 + F.rand(seed + 8) * 4950)
        .when(tx_type == "International Wire", (1000 + F.rand(seed + 9) * 39000) * scale)
        .when(tx_type == "Crypto Purchase", 50 + F.rand(seed + 10) * 2950)
        .when(tx_type == "P2P Payment", 10 + F.rand(seed + 11) * 1990)
        .otherwise((50 + F.rand(seed + 12) * 19950) * scale)
    )
    cross_border = (
        F.when(tx_type == "International Wire", 1)
        .when(is_cash, 0)
        .when(is_typology & (typology == "crypto"), F.when(F.rand(seed + 13) < 0.7, 1).otherwise(0))
        .when(tx_type == "Crypto Purchase", F.when(F.rand(seed + 14) < 0.3, 1).otherwise(0))
        .otherwise(F.when(F.rand(seed + 15) > 0.95, 1).otherwise(0))
    )
    return transactions.select(
        F.format_string("TX%05d-%04d", "id", "seq").alias("tx_id"),
        "customer_id",
        F.round(amount, 2).alias("amount"),
        cross_border.alias("is_cross_border"),
        "transaction_type",
    )


def build_network_df(spark, customers, count, customer_count, seed):
    """Log-in events. Ordinary customers each get their own IP. The ring shares the planted IPs."""
    logs = spark.range(1, count + 1).select(
        F.col("id").alias("log_id"),
        (F.pmod(F.col("id") - 1, F.lit(customer_count)) + 1).alias("id"),
    )
    logs = logs.join(customers.select("id", "customer_id", "ip_ring"), on="id", how="inner")

    # One address per customer from the 100.64.0.0/10 range (unique up to ~4M customers).
    personal_ip = F.format_string(
        "100.%d.%d.%d",
        (F.lit(64) + F.pmod(F.floor(F.col("id") / 65536), F.lit(64))).cast("int"),
        F.pmod(F.floor(F.col("id") / 256), F.lit(256)).cast("int"),
        F.pmod(F.col("id"), F.lit(256)).cast("int"),
    )
    # Hash-based draws stay reproducible after the join, unlike rand().
    wifi_draw = F.pmod(F.hash("log_id", F.lit(seed)), F.lit(10000)) / 100.0
    wifi_index = (F.pmod(F.hash("log_id", F.lit(seed + 1)), F.lit(len(PUBLIC_WIFI_IPS))) + 1).cast("int")
    wifi_ip = F.element_at(F.array(*[F.lit(ip) for ip in PUBLIC_WIFI_IPS]), wifi_index)

    return logs.select(
        "customer_id",
        F.when(F.col("ip_ring").isNotNull(), F.col("ip_ring"))
        .when(wifi_draw < PUBLIC_WIFI_RATE_PCT, wifi_ip)
        .otherwise(personal_ip)
        .alias("ip_address"),
    )


def build_feedback_df(spark, count, customer_count, seed):
    feedback = spark.range(1, count + 1)
    return feedback.select(
        F.format_string("ALT%05d", "id").alias("alert_id"),
        F.format_string(
            "C%05d",
            (F.floor(F.rand(seed) * customer_count) + 1).cast("int"),
        ).alias("customer_id"),
        weighted_choice(["True Positive", "False Positive"], [0.15, 0.85], seed + 1)
        .alias("investigator_disposition"),
        F.date_format(
            F.date_sub(F.current_date(), F.floor(F.rand(seed + 2) * 91).cast("int")),
            "yyyy-MM-dd",
        ).alias("review_date"),
        # Filled in by the review app (app/review_app.py) for decisions on stage 3 cases.
        F.lit(None).cast("string").alias("case_id"),
        F.lit(None).cast("string").alias("investigator_notes"),
        # Who made the decision. The review app records the signed-in Cloudera AI user;
        # these historical rows get synthetic IDs INV01 to INV08.
        F.format_string(
            "INV%02d", (F.floor(F.rand(seed + 3) * SYNTHETIC_INVESTIGATORS) + 1).cast("int")
        ).alias("investigator_id"),
    )


def random_note(notes, seed):
    """Pick one (document_type, text) pair at random, as a struct column."""
    structs = [F.struct(F.lit(doc).alias("document_type"), F.lit(text).alias("text")) for doc, text in notes]
    index = (F.floor(F.rand(seed) * len(notes)) + 1).cast("int")
    return F.element_at(F.array(*structs), index)


def build_notes_df(customers, seed):
    """Notes linked to customers: behaviour notes for hidden-risk customers, ring alerts, routine notes."""
    typology = F.col("hidden_typology")
    typology_note = F.when(typology == "structuring", random_note(TYPOLOGY_NOTES["structuring"], seed + 1))
    for offset, name in enumerate(["crypto", "wire"], start=2):
        typology_note = typology_note.when(typology == name, random_note(TYPOLOGY_NOTES[name], seed + offset))

    behaviour = customers.where(typology.isNotNull() & (F.rand(seed) < TYPOLOGY_NOTE_RATE)).select(
        "customer_id", typology_note.alias("note")
    )
    ring = customers.where(F.col("ip_ring").isNotNull() & (F.rand(seed + 4) < RING_NOTE_RATE)).select(
        "customer_id", random_note(RING_NOTES, seed + 5).alias("note")
    )
    benign = customers.where(typology.isNull() & (F.rand(seed + 6) < BENIGN_NOTE_RATE)).select(
        "customer_id", random_note(BENIGN_NOTES, seed + 7).alias("note")
    )
    return behaviour.unionByName(ring).unionByName(benign).select(
        "customer_id", F.col("note.document_type").alias("document_type"), F.col("note.text").alias("text")
    )


def write_table(spark, df, table_name):
    table = f"{DATABASE}.{table_name}"
    df.write.mode("overwrite").saveAsTable(table)
    print(f"Created {table} with {spark.table(table).count()} records.")


def remap_customer_ids(rows, customer_count):
    mapped_rows = []
    for row in rows:
        values = row.asDict()
        customer_number = int(values["customer_id"][1:])
        values["customer_id"] = f"C{(customer_number - 1) % customer_count + 1:05d}"
        mapped_rows.append(Row(**values))
    return mapped_rows


def print_hidden_risk_summary(customers):
    print("Hidden-risk customers planted (invisible to the rules engine):")
    summary = (
        customers.where(F.col("hidden_typology").isNotNull())
        .groupBy("hidden_typology")
        .agg(
            F.count("*").alias("customers"),
            F.sum(F.when(F.col("ip_ring").isNotNull(), 1).otherwise(0)).alias("in_ip_ring"),
            F.sum(F.when(F.col("historic_risk") == "High", 1).otherwise(0)).alias("labelled_high"),
        )
        .orderBy("hidden_typology")
        .collect()
    )
    for row in summary:
        print(
            f"  {row['hidden_typology']:<12} customers={row['customers']:>5} "
            f"in_ip_ring={row['in_ip_ring']:>5} labelled_high={row['labelled_high']:>5}"
        )


def main():
    customer_count = env_int("AML_CUSTOMER_COUNT", 5000)
    transaction_count = env_int("AML_TRANSACTION_COUNT", 50000)  # target total; actual varies by activity level
    network_count = env_int("AML_NETWORK_COUNT", 5000)
    feedback_count = env_int("AML_FEEDBACK_COUNT", 500)
    seed = env_int("AML_RANDOM_SEED", 42)

    #spark = SparkSession.builder.appName("AML_Database_Setup").enableHiveSupport().getOrCreate()
    conn = cmldata.get_connection(CONNECTION_NAME)
    spark = conn.get_spark_session()
    try:
        spark.sql(f"CREATE DATABASE IF NOT EXISTS {DATABASE} LOCATION \'{DL_LOCATION}\'")
        print(f"Database '{DATABASE}' is ready.")

        # Cached so transactions and network logs see the same hidden-risk assignments.
        customers = build_customer_df(spark, customer_count, seed).cache()

        write_table(spark, customers.select(*CUSTOMER_COLUMNS), "customers")
        print_hidden_risk_summary(customers)
        # Evaluation only: lets 2a_model_training.py measure how many planted customers
        # the model catches. Never use it as a model input; production has no such table.
        write_table(
            spark,
            customers.select(
                "customer_id",
                F.coalesce(F.col("hidden_typology"), F.lit("none")).alias("hidden_typology"),
                F.col("ip_ring").isNotNull().cast("int").alias("in_ip_ring"),
            ),
            "synthetic_ground_truth",
        )
        write_table(
            spark,
            build_transaction_df(customers, transaction_count / customer_count, seed + 100),
            "transactions",
        )
        write_table(
            spark,
            build_network_df(spark, customers, network_count, customer_count, seed + 200),
            "network_logs",
        )
        write_table(
            spark,
            build_feedback_df(spark, feedback_count, customer_count, seed + 300),
            "compliance_feedback",
        )

        media_data = [
            Row(customer_id="C00420", article_snippet="Authorities are investigating the holding company for international money laundering and tax evasion."),
            Row(customer_id="C00111", article_snippet="CEO indicted on federal charges of orchestrating a $50 million cryptocurrency Ponzi scheme and wire fraud."),
            Row(customer_id="C00444", article_snippet="Leaked documents reveal the entity's direct ties to sanctioned oligarchs through a network of offshore shell companies."),
            Row(customer_id="C00666", article_snippet="Arrest warrant issued for the suspect linked to a cross-border human trafficking and illicit funds network."),
            Row(customer_id="C00888", article_snippet="Regulatory bodies are scrutinizing the trade finance firm over suspected invoice manipulation and phantom shipments."),
            Row(customer_id="C01234", article_snippet="Financial watchdog issues a warning about the unlicensed brokerage firm soliciting illicit deposits from retail investors."),
            Row(customer_id="C00222", article_snippet="The bank faces a $2M fine for failing to implement adequate KYC procedures, though no active money laundering was proven."),
            Row(customer_id="C00050", article_snippet="The individual was recently cleared of all allegations regarding corporate fraud and reinstated to the board."),
            Row(customer_id="C00333", article_snippet="The individual was named as a victim in a widespread phishing scam that targeted local retail businesses."),
            Row(customer_id="C00777", article_snippet="The corporation successfully sued a former employee for embezzlement, recovering all stolen assets."),
            Row(customer_id="C00999", article_snippet="The family trust was entirely exonerated following a two-year tax fraud investigation by the revenue service."),
            Row(customer_id="C01000", article_snippet="Local business owner opens third bakery location in the downtown district."),
            Row(customer_id="C00555", article_snippet="Local entrepreneur wins 'Business Leader of the Year' award for community investments and philanthropic efforts."),
        ]
        media_data = remap_customer_ids(media_data, customer_count)
        write_table(spark, spark.createDataFrame(media_data), "adverse_media")

        agent_text_data = [
            Row(customer_id="C00010", document_type="SWIFT_Note", text="Payment for consulting services. Beneficiary located in standard jurisdiction. Invoice attached."),
            Row(customer_id="C00015", document_type="SWIFT_Note", text="Urgent wire transfer. Purpose vague: 'Management fees'. Routing through three intermediary shell banks."),
            Row(customer_id="C00100", document_type="Corp_Registry", text="Ultimate Beneficial Owner (UBO) clearly identified as local retail operator. Transparent structure."),
            Row(customer_id="C00200", document_type="Corp_Registry", text="Complex ownership structure. UBO obfuscated behind two layers of offshore holding companies in high-risk jurisdictions."),
        ]
        agent_text_data = remap_customer_ids(agent_text_data, customer_count)
        notes_df = spark.createDataFrame(agent_text_data).select("customer_id", "document_type", "text")
        notes_df = notes_df.unionByName(build_notes_df(customers, seed + 400))
        write_table(spark, notes_df, "unstructured_notes")

        customers.unpersist()
        print("Database setup complete. All tables are ready for querying.")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
