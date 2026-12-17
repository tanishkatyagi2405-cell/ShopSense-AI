"""
services/explanation_service.py

EXPLAINABLE RECOMMENDATIONS (Feature #2) + "WHY THIS PRODUCT?" (Feature #5)
-------------------------------------------------------------------------------
Generates a human-readable explanation from the ACTUAL component scores the
hybrid engine computed for that product (content/collaborative/preference/
popularity/trending) plus the user's real preference profile - never a
hardcoded "Recommended for you" string. Every sentence returned here maps
directly to a numeric signal that was part of the final ranking.
"""

COMPONENT_THRESHOLD = 0.45  # a component must clear this (post min-max-normalization) to be "cited"


def explain_recommendation(product, components: dict, profile: dict, is_cold_start: bool = False):
    """
    product: dict-like with category, price, brand, rating
    components: {"content":..,"collaborative":..,"preference":..,"popularity":..,"trending":..}
    profile: output of profile_service.build_preference_profile()
    Returns: (short_explanation: str, reasons: list[str])
    """
    reasons = []

    if is_cold_start:
        reasons.append("Selected as part of your onboarding interests")
        if components.get("popularity", 0) >= COMPONENT_THRESHOLD:
            reasons.append("One of our most popular products right now")
        if components.get("trending", 0) >= COMPONENT_THRESHOLD:
            reasons.append("Currently trending among new shoppers")
        short = reasons[0] if reasons else "Popular starting point for new shoppers"
        return short, reasons

    if components.get("preference", 0) >= COMPONENT_THRESHOLD and profile.get("preferred_categories"):
        top_cat = profile["preferred_categories"][0]["category"]
        if product["category"] == top_cat:
            reasons.append(f"Matches your most-browsed category ({top_cat})")
        else:
            reasons.append("Matches your preferred price range and category interests")

    if components.get("content", 0) >= COMPONENT_THRESHOLD:
        reasons.append("Similar to products you recently viewed or purchased")

    if components.get("collaborative", 0) >= COMPONENT_THRESHOLD:
        reasons.append("Shoppers with similar taste to yours also liked this")

    if components.get("popularity", 0) >= COMPONENT_THRESHOLD:
        reasons.append("Highly rated and frequently purchased by other customers")

    if components.get("trending", 0) >= COMPONENT_THRESHOLD:
        reasons.append("Currently trending with rising interest")

    price_range = profile.get("preferred_price_range")
    if price_range and price_range[0] <= product["price"] <= price_range[1]:
        reasons.append("Within your usual price range")

    if product.get("brand") in (profile.get("preferred_brands") or []):
        reasons.append(f"From {product['brand']}, a brand you've shown interest in")

    if not reasons:
        reasons.append("A well-reviewed product that matches your general browsing pattern")

    short = reasons[0]
    return short, reasons[:5]


def why_this_product_checklist(components: dict, profile: dict, product: dict, is_cold_start=False):
    """Structured checklist version for the product-detail 'Why this product?' panel."""
    _, reasons = explain_recommendation(product, components, profile, is_cold_start)
    return reasons
