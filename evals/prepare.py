from pathlib import Path

import pandas as pd

DATA = Path("evals/data/esci")
SAMPLE = Path("evals/data/sample")
QUERIES = 200 # Test queries
SEED = 42  


def main() -> None:
    examples = pd.read_parquet(DATA / "shopping_queries_dataset_examples.parquet", filters=[("product_locale", "==", "us"), ("split", "==", "train"), ("small_version", "==", 1)])
    selected = pd.Series(sorted(examples.query_id.unique())).sample(QUERIES, random_state=SEED)
    examples = examples[examples.query_id.isin(selected)] # Take random sample data

    products = pd.read_parquet(DATA / "shopping_queries_dataset_products.parquet", filters=[("product_locale", "==", "us"), ("product_id", "in", sorted(examples.product_id.unique()))])
    columns = ["product_id", "product_title", "product_description", "product_bullet_point", "product_brand", "product_color"]
    products = products[columns].drop_duplicates("product_id").fillna("")

    SAMPLE.mkdir(parents = True, exist_ok = True)
    examples[["query_id", "query", "product_id", "esci_label"]].to_parquet(SAMPLE / "judgements.parquet", index = False)
    products.to_parquet(SAMPLE / "products.parquet", index=False)

    print(f"queries:    {examples.query_id.nunique()}")
    print(f"products:   {len(products)}")
    print(f"judgements: {len(examples)}")
    print(examples.esci_label.value_counts().to_string())

    query = examples[examples.query_id == examples.query_id.iloc[0]].merge(products, on = "product_id")
    print(f"\nexample query: {query['query'].iloc[0]!r}")

    for row in query.sort_values("esci_label").head(5).itertuples():
        print(f"  {row.esci_label}  {row.product_title[:80]}")


if __name__ == "__main__":
    main()