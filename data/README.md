# Data guide

Data files are not stored in Git. This page explains them and how to rebuild them.

## Project data: `synthetic/`

A **made-up** Indian online store, January 2021 - December 2025. Prices are in INR. No real customers are included. **Never report results on it as real-world accuracy.**

### `customers.csv`: one row per customer

| Column | Meaning |
|---|---|
| `customer_id` | Unique customer code |
| `signup_date` | Day the account was created. Some are before 2021, when our order records begin |
| `birth_year` | Year of birth, optional at signup |
| `gender` | Gender, optional at signup |
| `city`, `state` | Customer location |
| `city_tier` | 1 = metro, 2 = mid-size city, 3 = small city |
| `acquisition_channel` | How the customer found the store |
| `marketing_opt_in` | Y if the customer accepts marketing messages |
| `has_gst_number` | Y if a business tax number is saved. A hint, not proof, of a business buyer |

### `products.csv`: one row per product

| Column | Meaning |
|---|---|
| `product_id` | Unique product code |
| `product_name` | Name shown in the store |
| `category`, `sub_category` | For example Fashion, Jacket |
| `brand` | Made-up brand name |
| `launch_mrp` | List price at launch. Do not use it for revenue, because prices change later |
| `launch_date` | First day on sale. Older products share one date just before 2021 |

### `orders.csv`: one row per order

| Column | Meaning |
|---|---|
| `order_id` | Unique order code |
| `customer_id` | Who ordered. Empty for guest checkout |
| `order_ts` | Date and time of the order |
| `sales_channel` | App or Website |
| `payment_method` | UPI, card, net banking or cash on delivery |
| `coupon_code` | Coupon entered. Empty if none |
| `coupon_discount` | Rupees taken off the **whole order**. Can be 0 if the order was too small for the coupon |
| `shipping_fee` | Delivery charge for the whole order |
| `order_status` | Delivered, Cancelled or Refused at Door. Only Delivered orders bring in money |

### `order_items.csv`: one row per product in an order

| Column | Meaning |
|---|---|
| `order_id`, `product_id` | Which order and which product |
| `quantity` | Units bought |
| `mrp` | List price of **one unit** on that day |
| `selling_price` | Price of **one unit** after product discount, before any coupon |

### `returns.csv`: one row per returned product

| Column | Meaning |
|---|---|
| `return_id` | Unique return code |
| `order_id`, `product_id` | What was returned |
| `return_ts` | Date and time of the return |
| `quantity` | Units returned |
| `refund_amount` | Total rupees refunded for this row |
| `reason` | Reason given by the customer |

### `support_tickets.csv`: one row per support request

| Column | Meaning |
|---|---|
| `ticket_id` | Unique ticket code |
| `order_id`, `customer_id` | Related order and customer |
| `opened_ts` | When the request was opened |
| `issue_type` | For example Late delivery |
| `resolution_hours` | Hours taken to solve it |
| `satisfaction_score` | 1 (bad) to 5 (great). Empty if the customer did not answer |

### `calendar_events.csv`: one row per event

| Column | Meaning |
|---|---|
| `event_name` | For example Diwali or Big Festive Sale |
| `event_type` | `festival` (real dates) or `store_sale` (invented) |
| `start_date`, `end_date` | First and last day |
| `announced_date` | When a store sale became known. Using a sale before this date is data leakage. Empty for festivals |
| `region` | All India, or the state where the festival matters most in this data |

### `cpi_monthly.csv`: one row per month

| Column | Meaning |
|---|---|
| `month` | First day of the month |
| `cpi_index` | India's consumer price level. Higher means things cost more |
| `is_estimated` | True after March 2025, where 2% yearly growth is assumed |

Discount %, RFM, festival share, segments and the target are **not** included. They are created in the project.

### `_ground_truth/`: do not open before finishing EDA

This folder holds the answers: hidden customer types, the real owner of guest orders, and the mistakes added on purpose. Use it only to check your work. Using it in a model is cheating.

## Source data: `raw/`

| Folder | Used for | Source and licence |
|---|---|---|
| `uci/` | Real order hours and wholesale order sizes, and the realism check | [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), CC BY 4.0 |
| `reference/fred_india_cpi.csv` | Price growth | [FRED](https://fred.stlouisfed.org/series/INDCPIALLMINMEI) |
| `amazon/`, `reference/events_uk_us.csv` | Not used | [Open e-commerce 1.0](https://doi.org/10.7910/DVN/YGLYDY), CC0 1.0; public dates |

All other behaviour in the synthetic store is an assumption.

## Rebuild

```
python scripts/convert_uci.py
python scripts/generate_synthetic.py
python scripts/check_synthetic.py
```
