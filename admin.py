"""
routes/admin.py
Admin-only dashboard: sales, product, customer, and recommendation analytics.
"""

import logging
from flask import Blueprint, render_template
from services import analytics_service
from utils import admin_required

logger = logging.getLogger("ecommerce_ai")
admin_bp = Blueprint("admin", __name__, url_prefix="/admin")


@admin_bp.route("/")
@admin_required
def dashboard():
    try:
        sales = analytics_service.sales_analytics()
        products = analytics_service.product_analytics()
        customers = analytics_service.customer_analytics()
        recs = analytics_service.recommendation_analytics()
    except Exception as e:
        logger.error(f"Failed to build admin analytics: {e}")
        raise
    return render_template("admin/dashboard.html", sales=sales, products=products,
                            customers=customers, recs=recs)
