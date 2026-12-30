import uuid
from datetime import datetime
from decimal import Decimal

from sqlalchemy import (BigInteger, CheckConstraint, DateTime, ForeignKey, Index, MetaData, Numeric, String, Text, UniqueConstraint, Uuid, func, text)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

class Base(DeclarativeBase):
    metadata = MetaData(naming_convention={
        "ix": "ix_%(table_name)s_%(column_0_N_name)s",
        "uq": "uq_%(table_name)s_%(column_0_N_name)s",
        "ck": "ck_%(table_name)s_%(constraint_name)s",
        "fk": "fk_%(table_name)s_%(column_0_name)s",
        "pk": "pk_%(table_name)s",
    })
    type_annotation_map = {datetime: DateTime(timezone=True), str: Text, dict: JSONB, list[str]: ARRAY(Text)}

# Database mixins for common columns and contraints.
class Id:
    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, server_default=text("uuidv7()"))

class Timestamps:
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(server_default=func.now(), onupdate=func.now())

def fk(target: str, ondelete: str = "CASCADE", **kw):
    return mapped_column(ForeignKey(target, ondelete=ondelete), **kw)

def one_of(column: str, *values: str) -> CheckConstraint:
    allowed = ", ".join(f"'{v}'" for v in values)
    return CheckConstraint(f"{column} IN ({allowed})", name=column)

def code(length: int, **kw):
    return mapped_column(String(length), **kw)

def empty_json():
    return mapped_column(server_default=text("'{}'"))

# --- Users and Sellers ---

class User(Id, Timestamps, Base):
    __tablename__ = "users"
    __table_args__ = (one_of("status", "active", "disabled", "deleted"),)
    email: Mapped[str]
    display_name: Mapped[str | None]
    status: Mapped[str] = code(16, server_default="active")

Index("uq_users_email_lower", func.lower(User.email), unique=True)

class ShopPreference(Timestamps, Base):
    __tablename__ = "shop_preferences"
    __table_args__ = (CheckConstraint("budget_max_minor >= 0", name="budget"), 
                      CheckConstraint("min_rating BETWEEN 0 AND 5", name="min_rating"), 
                      CheckConstraint("max_delivery_days > 0", name="delivery"))
    user_id: Mapped[uuid.UUID] = fk("users.id", primary_key=True)
    country: Mapped[str] = code(2)
    currency: Mapped[str] = code(3)
    budget_max_minor: Mapped[int | None] = mapped_column(BigInteger)
    min_rating: Mapped[Decimal | None] = mapped_column(Numeric(2, 1))
    max_delivery_days: Mapped[int | None]
    blocked_seller_ids: Mapped[list[uuid.UUID]] = mapped_column(ARRAY(Uuid), server_default=text("'{}'"))
    options: Mapped[dict] = empty_json()

class Seller(Id, Timestamps, Base):
    __tablename__ = "sellers"
    __table_args__ = (one_of("status", "pending", "active", "suspended", "closed"), 
                      CheckConstraint("rating BETWEEN 0 AND 5", name="rating"))
    slug: Mapped[str] = mapped_column(unique=True)
    name: Mapped[str]
    legal_name: Mapped[str | None]
    country: Mapped[str] = code(2)
    status: Mapped[str] = code(16, server_default="pending")
    rating: Mapped[Decimal | None] = mapped_column(Numeric(2, 1))

class Warehouse(Id, Timestamps, Base):
    __tablename__ = "warehouses"
    __table_args__ = (UniqueConstraint("seller_id", "code"),)
    seller_id: Mapped[uuid.UUID] = fk("sellers.id")
    code: Mapped[str] = mapped_column(String(32))
    country: Mapped[str] = mapped_column(String(2))
    city: Mapped[str | None]
    active: Mapped[bool] = mapped_column(server_default=text("true"))

class ShipMethod(Id, Timestamps, Base):
    __tablename__ = "ship_methods"
    __table_args__ = (UniqueConstraint("seller_id", "country", "currency", "service"), 
                      one_of("service", "standard", "express", "pickup"), 
                      CheckConstraint("cost_minor >= 0 AND free_over_minor >= 0", name="cost"), 
                      CheckConstraint("min_days >= 0 AND max_days >= min_days", name="days"))
    seller_id: Mapped[uuid.UUID] = fk("sellers.id")
    country: Mapped[str] = code(2)
    currency: Mapped[str] = code(3)
    service: Mapped[str] = code(16)
    cost_minor: Mapped[int] = mapped_column(BigInteger)
    free_over_minor: Mapped[int | None] = mapped_column(BigInteger)
    min_days: Mapped[int]
    max_days: Mapped[int]

class ReturnPolicy(Id, Timestamps, Base):
    __tablename__ = "return_policies"
    __table_args__ = (UniqueConstraint("seller_id", "name"), 
                      CheckConstraint("window_days >= 0", name="window"), 
                      one_of("return_shipping_paid_by", "seller", "buyer"))
    seller_id: Mapped[uuid.UUID] = fk("sellers.id")
    name: Mapped[str]
    window_days: Mapped[int]
    return_shipping_paid_by: Mapped[str] = code(8)
    conditions: Mapped[str | None]


# --- Product Catalog ---

class Brand(Id, Timestamps, Base):
    __tablename__ = "brands"
    slug: Mapped[str] = mapped_column(unique=True)
    name: Mapped[str]

class Category(Id, Timestamps, Base):
    __tablename__ = "categories"
    __table_args__ = (Index("ix_categories_path_prefix", "path", postgresql_ops={"path": "text_pattern_ops"}),)
    parent_id: Mapped[uuid.UUID | None] = fk("categories.id", "RESTRICT", index=True)
    name: Mapped[str]
    path: Mapped[str] = mapped_column(unique=True)

class CategoryAttribute(Id, Base):
    __tablename__ = "category_attributes"
    __table_args__ = (UniqueConstraint("category_id", "key"), 
                      one_of("data_type", "text", "number", "boolean", "enum"))
    category_id: Mapped[uuid.UUID] = fk("categories.id")
    key: Mapped[str] = mapped_column(String(64))
    label: Mapped[str]
    data_type: Mapped[str] = code(8)
    unit: Mapped[str | None]
    allowed_values: Mapped[list[str] | None]
    required: Mapped[bool] = mapped_column(server_default=text("false"))
    filterable: Mapped[bool] = mapped_column(server_default=text("false"))

class Product(Id, Timestamps, Base):
    __tablename__ = "products"
    __table_args__ = (one_of("status", "draft", "in_review", "active", "blocked", "archived"),
                      CheckConstraint("rating_average BETWEEN 0 AND 5", name="rating"),
                      CheckConstraint("rating_count >= 0", name="rating_count"),
                      Index("ix_products_attributes", "attributes", postgresql_using="gin"),)
    slug: Mapped[str] = mapped_column(unique=True)
    brand_id: Mapped[uuid.UUID | None] = fk("brands.id", "SET NULL", index=True)
    category_id: Mapped[uuid.UUID] = fk("categories.id", "RESTRICT", index=True)
    title: Mapped[str]
    description: Mapped[str]
    highlights: Mapped[list[str]] = mapped_column(server_default=text("'{}'"))
    attributes: Mapped[dict] = empty_json()
    status: Mapped[str] = code(16, server_default="draft")
    rating_average: Mapped[Decimal | None] = mapped_column(Numeric(2, 1))
    rating_count: Mapped[int] = mapped_column(server_default=text("0"))
    content_hash: Mapped[str | None] = mapped_column(String(64))

class ProductVariant(Id, Timestamps, Base):
    __tablename__ = "product_variants"
    __table_args__ = (CheckConstraint("weight_grams > 0", name="weight"),
                      CheckConstraint("length_mm > 0 AND width_mm > 0 AND height_mm > 0", name="size"))
    product_id: Mapped[uuid.UUID] = fk("products.id", index=True)
    sku: Mapped[str] = mapped_column(String(64), unique=True)
    gtin: Mapped[str | None] = mapped_column(String(14), unique=True)
    options: Mapped[dict] = empty_json()
    weight_grams: Mapped[int | None]
    length_mm: Mapped[int | None]
    width_mm: Mapped[int | None]
    height_mm: Mapped[int | None]
    active: Mapped[bool] = mapped_column(server_default=text("true"))

class ProductMedia(Id, Base):
    __tablename__ = "product_media"
    __table_args__ = (one_of("kind", "image", "video"),
                      UniqueConstraint("product_id", "position"))
    product_id: Mapped[uuid.UUID] = fk("products.id")
    variant_id: Mapped[uuid.UUID | None] = fk("product_variants.id", index=True)
    kind: Mapped[str] = code(8, server_default="image")
    url: Mapped[str]
    alt_text: Mapped[str | None]
    position: Mapped[int]


# --- Selling: Offers, Prices, Stock ---

class Offer(Id, Timestamps, Base):
    __tablename__ = "offers"
    __table_args__ = (UniqueConstraint("variant_id", "seller_id", "condition"),
                      UniqueConstraint("seller_id", "seller_sku"),
                      one_of("condition", "new", "refurbished", "used"),
                      one_of("status", "draft", "active", "paused", "ended"),
                      CheckConstraint("handling_days >= 0", name="handling"))
    variant_id: Mapped[uuid.UUID] = fk("product_variants.id", "RESTRICT")
    seller_id: Mapped[uuid.UUID] = fk("sellers.id", "RESTRICT")
    seller_sku: Mapped[str] = mapped_column(String(64))
    return_policy_id: Mapped[uuid.UUID | None] = fk("return_policies.id", "SET NULL")
    condition: Mapped[str] = code(16, server_default="new")
    status: Mapped[str] = code(8, server_default="draft")
    handling_days: Mapped[int] = mapped_column(server_default=text("1"))

class Price(Id, Base):
    __tablename__ = "prices"
    __table_args__ = (
        one_of("kind", "regular", "sale"),
        CheckConstraint("amount_minor >= 0", name="amount"),
        CheckConstraint("ends_at > starts_at", name="period"),
        Index("uq_prices_open", "offer_id", "currency", "kind", unique=True, postgresql_where=text("ends_at IS NULL")),
        Index(None, "offer_id", "currency", "starts_at"),
    )
    offer_id: Mapped[uuid.UUID] = fk("offers.id")
    currency: Mapped[str] = code(3)
    kind: Mapped[str] = code(8, server_default="regular")
    amount_minor: Mapped[int] = mapped_column(BigInteger)
    starts_at: Mapped[datetime] = mapped_column(server_default=func.now())
    ends_at: Mapped[datetime | None]

class Inventory(Timestamps, Base):
    __tablename__ = "inventory"
    __table_args__ = (CheckConstraint("reserved >= 0 AND reserved <= on_hand", name="reserved"),)
    offer_id: Mapped[uuid.UUID] = fk("offers.id", primary_key=True)
    warehouse_id: Mapped[uuid.UUID] = fk("warehouses.id", primary_key=True, index=True)
    on_hand: Mapped[int] = mapped_column(server_default=text("0"))
    reserved: Mapped[int] = mapped_column(server_default=text("0"))

class InventoryMovement(Base):
    __tablename__ = "inventory_movements"
    __table_args__ = (one_of("reason", "receipt", "sale", "return", "adjustment", "damage"),
                      CheckConstraint("quantity <> 0", name="quantity"),
                      Index(None, "offer_id", "created_at"))
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    offer_id: Mapped[uuid.UUID] = fk("offers.id", "RESTRICT")
    warehouse_id: Mapped[uuid.UUID] = fk("warehouses.id", "RESTRICT")
    quantity: Mapped[int]
    reason: Mapped[str] = code(16)
    reference: Mapped[str | None]
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


# --- Customer Feedback ---

class Review(Id, Timestamps, Base):
    __tablename__ = "reviews"
    __table_args__ = (UniqueConstraint("product_id", "user_id"),
                      CheckConstraint("rating BETWEEN 1 AND 5", name="rating"),
                      one_of("status", "pending", "published", "rejected"))
    product_id: Mapped[uuid.UUID] = fk("products.id")
    user_id: Mapped[uuid.UUID] = fk("users.id", index=True)
    rating: Mapped[int]
    title: Mapped[str | None]
    body: Mapped[str | None]
    verified_purchase: Mapped[bool] = mapped_column(server_default=text("false"))
    status: Mapped[str] = code(16, server_default="pending")

class SearchEvent(Id, Base):
    __tablename__ = "search_events"
    __table_args__ = (Index(None, "created_at"),)
    user_id: Mapped[uuid.UUID | None] = fk("users.id", "SET NULL", index=True)
    session_id: Mapped[str] = mapped_column(String(64))
    query: Mapped[str]
    filters: Mapped[dict] = empty_json()
    result_ids: Mapped[list[uuid.UUID]] = mapped_column(ARRAY(Uuid))
    ranker_version: Mapped[str] = mapped_column(String(32))
    latency_ms: Mapped[int]
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())

class ProductEvent(Base):
    __tablename__ = "product_events"
    __table_args__ = (one_of("action", "view", "click", "add_to_cart", "purchase"),
                      Index(None, "product_id", "created_at"))
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    search_event_id: Mapped[uuid.UUID | None] = fk("search_events.id", "SET NULL", index=True)
    product_id: Mapped[uuid.UUID] = fk("products.id")
    action: Mapped[str] = code(16)
    position: Mapped[int | None]
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())

# --- Search Index Sync ---

class Outbox(Base):
    __tablename__ = "outbox"
    __table_args__ = (one_of("action", "upsert", "delete"),
                      Index("ix_outbox_pending", "id",
                            postgresql_where=text("processed_at IS NULL")))
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    product_id: Mapped[uuid.UUID]
    action: Mapped[str] = code(8)
    attempts: Mapped[int] = mapped_column(server_default=text("0"))
    last_error: Mapped[str | None]
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    processed_at: Mapped[datetime | None]

class ProductIndexState(Base):
    __tablename__ = "product_index_state"
    product_id: Mapped[uuid.UUID] = fk("products.id", primary_key=True)
    collection: Mapped[str] = mapped_column(String(64), primary_key=True)
    content_hash: Mapped[str] = mapped_column(String(64))
    indexed_at: Mapped[datetime] = mapped_column(server_default=func.now())