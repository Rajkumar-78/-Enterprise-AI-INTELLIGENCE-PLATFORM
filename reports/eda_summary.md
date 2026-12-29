# Exploratory Data Analysis Report

## Source inventory
- data/raw/customers.csv: 150 rows; columns: customer_id, tenure_months, monthly_spend, support_tickets, contract, segment, churn
- data/raw/sales.csv: 450 rows; columns: transaction_id, customer_id, month, region, revenue
- data/raw/support_tickets.csv: 6 rows; columns: ticket_id, text, category, priority
- data/raw/employees.json: 5 rows; columns: employee_id, department, tenure_years

## Data quality
- Customers: 150 rows after duplicate removal.
- Sales: 450 rows after duplicate removal.
- Support tickets: 6 rows after duplicate removal.
- Missing numeric values are median-imputed; missing text values are labeled Unknown.
- Join outputs include left, inner and outer joins on customer_id.

## Sales overview
- Total transaction revenue: 359,199.44.
- Unique customers in sales: 137.
- Monthly revenue groups: 6.

## Limitations
- Sample records are synthetic and should not be interpreted as production customer data.
- External REST enrichment is implemented as an opt-in helper; no third-party service is called during this offline EDA run.

## Visualizations
- Monthly Revenue: reports/01_revenue_line.png
- Revenue by Region: reports/02_region_bar.png
- Revenue Distribution: reports/03_revenue_histogram.png
- Tenure vs Monthly Spend: reports/04_tenure_spend_scatter.png
- Average Spend by Segment: reports/05_segment_bar.png
