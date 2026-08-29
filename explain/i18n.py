"""
Merchant-facing language.

Most of Razorpay's merchant base does not read English comfortably. A fraud
explanation the shopkeeper cannot read is the same as no explanation, so
language is not a nice-to-have here -- it is the difference between the tool
working and not working.

The design keeps every user-visible string in this one file. Adding a language
is a translation task, not a code change, and the pipeline never has to know
which language it is producing.

"""

LANGUAGES = {
    "en": "English",
    "hi": "हिन्दी (Hindi)",
    "as": "অসমীয়া (Assamese)",
    "hinglish": "Hinglish",
}

# Whether each language's strings have been checked by a fluent speaker.
# Shown in the UI so nobody mistakes a draft for a reviewed translation.
REVIEWED = {"en": True, "hi": True, "as": True, "hinglish": True}

# Plain-language name for each model feature, per language.
FEATURE_LABELS = {
    "en": {
        "amount_inr": "order value",
        "amount_vs_customer_avg": "order value vs this customer's usual",
        "hours_since_last_txn": "time since their last order",
        "txn_hour": "time of day the order was placed",
        "customer_account_age_days": "how long this customer has had an account",
        "device_first_seen_days": "how long we've seen this device",
        "num_txns_last_24h": "orders placed in the last 24 hours",
        "billing_shipping_distance_km": "distance between billing and delivery address",
        "failed_attempts_last_1h": "failed payment attempts in the last hour",
        "is_new_payment_method": "payment method",
        "email_domain_is_disposable": "email address type",
        "shipping_pincode_risk_score": "delivery pincode risk rating",
    },
    "hi": {
        "amount_inr": "ऑर्डर की रकम",
        "amount_vs_customer_avg": "इस ग्राहक के आम ऑर्डर से तुलना",
        "hours_since_last_txn": "पिछले ऑर्डर को कितना समय हुआ",
        "txn_hour": "ऑर्डर किस समय आया",
        "customer_account_age_days": "ग्राहक का खाता कितना पुराना है",
        "device_first_seen_days": "यह डिवाइस कब से दिख रहा है",
        "num_txns_last_24h": "पिछले 24 घंटे में कितने ऑर्डर",
        "billing_shipping_distance_km": "बिलिंग और डिलीवरी पते की दूरी",
        "failed_attempts_last_1h": "पिछले एक घंटे में फेल हुए पेमेंट",
        "is_new_payment_method": "पेमेंट का तरीका",
        "email_domain_is_disposable": "ईमेल का प्रकार",
        "shipping_pincode_risk_score": "डिलीवरी पिनकोड की जोखिम रेटिंग",
    },
    "as": {
        "amount_inr": "অৰ্ডাৰৰ পৰিমাণ",
        "amount_vs_customer_avg": "এই গ্ৰাহকৰ সাধাৰণ অৰ্ডাৰৰ তুলনাত",
        "hours_since_last_txn": "যোৱা অৰ্ডাৰৰ পিছত কিমান সময়",
        "txn_hour": "অৰ্ডাৰটো কোন সময়ত আহিল",
        "customer_account_age_days": "গ্ৰাহকৰ একাউণ্ট কিমান পুৰণি",
        "device_first_seen_days": "এই ডিভাইচটো কিমান দিনৰ পৰা দেখা গৈছে",
        "num_txns_last_24h": "যোৱা ২৪ ঘণ্টাত কিমান অৰ্ডাৰ",
        "billing_shipping_distance_km": "বিলিং আৰু ডেলিভাৰি ঠিকনাৰ দূৰত্ব",
        "failed_attempts_last_1h": "যোৱা এঘণ্টাত বিফল হোৱা পেমেণ্ট",
        "is_new_payment_method": "পেমেণ্টৰ ধৰণ",
        "email_domain_is_disposable": "ইমেইলৰ প্ৰকাৰ",
        "shipping_pincode_risk_score": "ডেলিভাৰি পিনক'ডৰ বিপদ ৰেটিং",
    },
    "hinglish": {
        "amount_inr": "order ki amount",
        "amount_vs_customer_avg": "is customer ke normal order se comparison",
        "hours_since_last_txn": "pichhle order ko kitna time hua",
        "txn_hour": "order kis time aaya",
        "customer_account_age_days": "customer ka account kitna purana hai",
        "device_first_seen_days": "ye device kab se dikh raha hai",
        "num_txns_last_24h": "pichhle 24 ghante mein kitne order",
        "billing_shipping_distance_km": "billing aur delivery address ki duri",
        "failed_attempts_last_1h": "pichhle ek ghante mein fail hue payment",
        "is_new_payment_method": "payment ka tarika",
        "email_domain_is_disposable": "email ka type",
        "shipping_pincode_risk_score": "delivery pincode ki risk rating",
    },
}

# Values for the two binary features, per language.
BINARY_LABELS = {
    "en": {
        "is_new_payment_method": {0: "a card/UPI they've used before",
                                  1: "a payment method never used before"},
        "email_domain_is_disposable": {0: "a normal email domain",
                                       1: "a disposable/throwaway email domain"},
    },
    "hi": {
        "is_new_payment_method": {0: "पहले इस्तेमाल किया हुआ कार्ड/UPI",
                                  1: "पहले कभी इस्तेमाल न किया गया तरीका"},
        "email_domain_is_disposable": {0: "सामान्य ईमेल",
                                       1: "फेंकने वाला अस्थायी ईमेल"},
    },
    "as": {
        "is_new_payment_method": {0: "আগতে ব্যৱহাৰ কৰা কাৰ্ড/UPI",
                                  1: "আগতে কেতিয়াও ব্যৱহাৰ নকৰা ধৰণ"},
        "email_domain_is_disposable": {0: "সাধাৰণ ইমেইল",
                                       1: "অস্থায়ী ইমেইল"},
    },
    "hinglish": {
        "is_new_payment_method": {0: "pehle use kiya hua card/UPI",
                                  1: "pehle kabhi use na kiya gaya tarika"},
        "email_domain_is_disposable": {0: "normal email",
                                       1: "throwaway temporary email"},
    },
}

# Sentence templates. {body} is the joined factor list, {top} a single factor.
TEMPLATES = {
    "en": {
        "flagged": "This order was flagged mainly because of {body}.",
        "flagged_nofactor": "This order was flagged, but no single factor stands out clearly.",
        "clear_mild": ("This order looks fine overall. The only thing slightly unusual "
                       "is {top}, but it is not enough to worry about."),
        "clear_none": "Nothing about this order stands out. It looks like your normal traffic.",
        "and": "and",
    },
    "hi": {
        "flagged": "यह ऑर्डर मुख्य रूप से {body} की वजह से रोका गया है।",
        "flagged_nofactor": "यह ऑर्डर रोका गया है, लेकिन कोई एक साफ़ वजह नहीं दिख रही।",
        "clear_mild": ("यह ऑर्डर ठीक लग रहा है। बस {top} थोड़ा अलग है, "
                       "लेकिन चिंता की बात नहीं है।"),
        "clear_none": "इस ऑर्डर में कुछ भी असामान्य नहीं है। यह आपके आम ऑर्डर जैसा ही है।",
        "and": "और",
    },
    "as": {
        "flagged": "এই অৰ্ডাৰটো মুখ্যতঃ {body}ৰ বাবে ৰখোৱা হৈছে।",
        "flagged_nofactor": "এই অৰ্ডাৰটো ৰখোৱা হৈছে, কিন্তু কোনো এটা স্পষ্ট কাৰণ নাই।",
        "clear_mild": ("এই অৰ্ডাৰটো ঠিকেই আছে। কেৱল {top} অলপ বেলেগ, "
                       "কিন্তু চিন্তা কৰাৰ প্ৰয়োজন নাই।"),
        "clear_none": "এই অৰ্ডাৰত অস্বাভাৱিক একো নাই। ই আপোনাৰ সাধাৰণ অৰ্ডাৰৰ দৰেই।",
        "and": "আৰু",
    },
    "hinglish": {
        "flagged": "Ye order mainly {body} ki wajah se roka gaya hai.",
        "flagged_nofactor": "Ye order roka gaya hai, lekin koi ek clear wajah nahi dikh rahi.",
        "clear_mild": ("Ye order theek lag raha hai. Bas {top} thoda alag hai, "
                       "lekin worry ki baat nahi hai."),
        "clear_none": "Is order mein kuch bhi unusual nahi hai. Ye aapke normal orders jaisa hi hai.",
        "and": "aur",
    },
}

# The four bounded actions. The LLM may never invent one outside this set.
ACTION_TEXT = {
    "en": {
        "SAFE_TO_SHIP": "Looks normal. Go ahead and ship.",
        "VERIFY_FIRST": "Call or message the customer to confirm before shipping.",
        "HOLD_REVIEW": "Hold this order. Do not ship until someone reviews it.",
        "DO_NOT_SHIP": "Do not ship. This matches a known fraud pattern.",
    },
    "hi": {
        "SAFE_TO_SHIP": "सब ठीक लग रहा है। भेज दीजिए।",
        "VERIFY_FIRST": "भेजने से पहले ग्राहक को कॉल या मैसेज करके पुष्टि कर लें।",
        "HOLD_REVIEW": "इस ऑर्डर को रोक लें। जाँच होने तक न भेजें।",
        "DO_NOT_SHIP": "मत भेजिए। यह धोखाधड़ी के जाने-पहचाने पैटर्न से मेल खाता है।",
    },
    "as": {
        "SAFE_TO_SHIP": "সকলো ঠিকেই আছে। পঠিয়াই দিয়ক।",
        "VERIFY_FIRST": "পঠোৱাৰ আগতে গ্ৰাহকক ফোন বা মেছেজ কৰি নিশ্চিত হওক।",
        "HOLD_REVIEW": "এই অৰ্ডাৰটো ৰাখক। পৰীক্ষা নোহোৱালৈকে নপঠিয়াব।",
        "DO_NOT_SHIP": "নপঠিয়াব। ই জনা প্ৰতাৰণাৰ আৰ্হিৰ সৈতে মিলে।",
    },
    "hinglish": {
        "SAFE_TO_SHIP": "Sab theek lag raha hai. Bhej dijiye.",
        "VERIFY_FIRST": "Bhejne se pehle customer ko call ya message karke confirm kar lein.",
        "HOLD_REVIEW": "Is order ko rok lein. Jaanch hone tak mat bhejiye.",
        "DO_NOT_SHIP": "Mat bhejiye. Ye fraud ke known pattern se match karta hai.",
    },
}

# Value formatting. Numbers stay in Latin digits everywhere -- Indian merchants
# read amounts in Latin digits regardless of script, and Devanagari numerals in
# a rupee figure look wrong to most readers.
VALUE_FORMATS = {
    "amount_inr": "₹{:,.0f}",
    "amount_vs_customer_avg": "{:.1f}x",
    "hours_since_last_txn": "{:.1f}h",
    "txn_hour": "{:.0f}:00",
    "customer_account_age_days": "{:.0f}d",
    "device_first_seen_days": "{:.0f}d",
    "num_txns_last_24h": "{:.0f}",
    "billing_shipping_distance_km": "{:.0f} km",
    "failed_attempts_last_1h": "{:.0f}",
    "shipping_pincode_risk_score": "{:.0f}/100",
}


def label(feature: str, lang: str = "en") -> str:
    return FEATURE_LABELS.get(lang, FEATURE_LABELS["en"]).get(
        feature, FEATURE_LABELS["en"].get(feature, feature)
    )


def value_display(feature: str, raw: float, lang: str = "en") -> str:
    if feature in BINARY_LABELS.get(lang, BINARY_LABELS["en"]):
        table = BINARY_LABELS.get(lang, BINARY_LABELS["en"])[feature]
        return table[int(round(raw))]
    return VALUE_FORMATS.get(feature, "{}").format(raw)


def template(key: str, lang: str = "en") -> str:
    return TEMPLATES.get(lang, TEMPLATES["en"])[key]


def action_text(key: str, lang: str = "en") -> str:
    return ACTION_TEXT.get(lang, ACTION_TEXT["en"])[key]
