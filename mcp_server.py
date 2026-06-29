from mcp.server.fastmcp import FastMCP
import pandas as pd
import os

# Initialize FastMCP Server
mcp = FastMCP("SupplyChainRiskServer")

# Load DataFrames
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
products_df = pd.read_csv(os.path.join(DATA_DIR, "products.csv"))
suppliers_df = pd.read_csv(os.path.join(DATA_DIR, "suppliers.csv"))
shipments_df = pd.read_csv(os.path.join(DATA_DIR, "shipments.csv"))
orders_df = pd.read_csv(os.path.join(DATA_DIR, "orders.csv"))

@mcp.tool()
def get_order_details(order_id: str) -> str:
    """Get details of an order including its status and shipment information."""
    order = orders_df[orders_df['order_id'] == order_id]
    if order.empty:
        return f"Order {order_id} not found."
    
    shipment = shipments_df[shipments_df['order_id'] == order_id]
    shipment_info = shipment.to_dict(orient="records")[0] if not shipment.empty else "No shipment info available."
    
    return f"Order Details: {order.to_dict(orient='records')[0]}\nShipment Details: {shipment_info}"

@mcp.tool()
def get_inventory(product_id: str) -> str:
    """Get inventory levels and product name for a specific product."""
    prod = products_df[products_df['product_id'] == product_id]
    if prod.empty:
        return f"Product {product_id} not found."
    return str(prod[['product_id', 'product_name', 'current_stock', 'reorder_level']].to_dict(orient='records')[0])

@mcp.tool()
def get_supplier_details(product_id: str) -> str:
    """Get supplier details (name and lead time) for a given product."""
    prod = products_df[products_df['product_id'] == product_id]
    if prod.empty:
         return f"Product {product_id} not found."
    
    supplier_id = prod.iloc[0]['supplier_id']
    supplier = suppliers_df[suppliers_df['supplier_id'] == supplier_id]
    if supplier.empty:
         return f"Supplier {supplier_id} not found."
    return str(supplier.to_dict(orient='records')[0])

@mcp.tool()
def get_delayed_shipments() -> str:
    """Retrieve a list of all currently delayed shipments."""
    delayed = shipments_df[shipments_df['status'] == 'Delayed']
    if delayed.empty:
        return "No delayed shipments currently."
    return str(delayed.to_dict(orient='records'))

@mcp.tool()
def get_low_stock_products() -> str:
    """Get products whose current stock has fallen below their reorder level."""
    low_stock = products_df[products_df['current_stock'] < products_df['reorder_level']]
    if low_stock.empty:
        return "No products are currently low in stock."
    return str(low_stock[['product_id', 'product_name', 'current_stock', 'reorder_level']].to_dict(orient='records'))

@mcp.tool()
def recommend_reorder(product_id: str) -> str:
    """Recommend reorder actions based on inventory levels and supplier lead time."""
    prod = products_df[products_df['product_id'] == product_id]
    if prod.empty:
         return "Product not found."
    
    supplier_id = prod.iloc[0]['supplier_id']
    supplier = suppliers_df[suppliers_df['supplier_id'] == supplier_id]
    
    stock = prod.iloc[0]['current_stock']
    reorder = prod.iloc[0]['reorder_level']
    lead_time = supplier.iloc[0]['lead_time_days'] if not supplier.empty else "Unknown"
    
    if stock < reorder:
        return f"Recommendation: Reorder immediately. Stock ({stock}) is below the reorder level ({reorder}). Supplier lead time is {lead_time} days."
    else:
        return f"Recommendation: No immediate reorder needed. Stock ({stock}) is healthy. Supplier lead time is {lead_time} days."

if __name__ == "__main__":
    mcp.run()
