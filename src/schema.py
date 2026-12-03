import math
from enum import Enum
from numbers import Integral, Real
from typing import Iterable, Mapping


class Gender(str, Enum):
    FEMALE = "Female"
    MALE = "Male"


class YesNo(str, Enum):
    NO = "No"
    YES = "Yes"


class Offer(str, Enum):
    NONE = "None"
    OFFER_A = "Offer A"
    OFFER_B = "Offer B"
    OFFER_C = "Offer C"
    OFFER_D = "Offer D"
    OFFER_E = "Offer E"


class MultipleLines(str, Enum):
    NO = "No"
    YES = "Yes"
    NO_PHONE_SERVICE = "No Phone Service"


class InternetType(str, Enum):
    CABLE = "Cable"
    DSL = "DSL"
    FIBER_OPTIC = "Fiber Optic"
    NO_INTERNET_SERVICE = "No Internet Service"


class InternetServiceOption(str, Enum):
    NO = "No"
    YES = "Yes"
    NO_INTERNET_SERVICE = "No Internet Service"


class Contract(str, Enum):
    MONTH_TO_MONTH = "Month-to-Month"
    ONE_YEAR = "One Year"
    TWO_YEAR = "Two Year"


class PaymentMethod(str, Enum):
    BANK_WITHDRAWAL = "Bank Withdrawal"
    CREDIT_CARD = "Credit Card"
    MAILED_CHECK = "Mailed Check"


API_TO_MODEL_FIELDS = {
    "gender": "Gender",
    "age": "Age",
    "married": "Married",
    "number_of_dependents": "Number of Dependents",
    "number_of_referrals": "Number of Referrals",
    "offer": "Offer",
    "phone_service": "Phone Service",
    "multiple_lines": "Multiple Lines",
    "internet_service": "Internet Service",
    "internet_type": "Internet Type",
    "online_security": "Online Security",
    "online_backup": "Online Backup",
    "device_protection_plan": "Device Protection Plan",
    "premium_tech_support": "Premium Tech Support",
    "streaming_tv": "Streaming TV",
    "streaming_movies": "Streaming Movies",
    "streaming_music": "Streaming Music",
    "unlimited_data": "Unlimited Data",
    "contract": "Contract",
    "paperless_billing": "Paperless Billing",
    "payment_method": "Payment Method",
    "monthly_charge": "Monthly Charge",
}

CUSTOM_MODEL_FEATURES = tuple(API_TO_MODEL_FIELDS.values())

MODEL_CATEGORICAL_OPTIONS = {
    "Gender": tuple(item.value for item in Gender),
    "Married": tuple(item.value for item in YesNo),
    "Offer": tuple(item.value for item in Offer),
    "Phone Service": tuple(item.value for item in YesNo),
    "Multiple Lines": tuple(item.value for item in MultipleLines),
    "Internet Service": tuple(item.value for item in YesNo),
    "Internet Type": tuple(item.value for item in InternetType),
    "Online Security": tuple(item.value for item in InternetServiceOption),
    "Online Backup": tuple(item.value for item in InternetServiceOption),
    "Device Protection Plan": tuple(
        item.value for item in InternetServiceOption
    ),
    "Premium Tech Support": tuple(
        item.value for item in InternetServiceOption
    ),
    "Streaming TV": tuple(item.value for item in InternetServiceOption),
    "Streaming Movies": tuple(
        item.value for item in InternetServiceOption
    ),
    "Streaming Music": tuple(
        item.value for item in InternetServiceOption
    ),
    "Unlimited Data": tuple(item.value for item in InternetServiceOption),
    "Contract": tuple(item.value for item in Contract),
    "Paperless Billing": tuple(item.value for item in YesNo),
    "Payment Method": tuple(item.value for item in PaymentMethod),
}

API_CATEGORY_OPTIONS = {
    "gender": MODEL_CATEGORICAL_OPTIONS["Gender"],
    "married": MODEL_CATEGORICAL_OPTIONS["Married"],
    "offer": MODEL_CATEGORICAL_OPTIONS["Offer"],
    "phone_service": MODEL_CATEGORICAL_OPTIONS["Phone Service"],
    "multiple_lines": MODEL_CATEGORICAL_OPTIONS["Multiple Lines"],
    "internet_service": MODEL_CATEGORICAL_OPTIONS["Internet Service"],
    "internet_type": MODEL_CATEGORICAL_OPTIONS["Internet Type"],
    "online_security": MODEL_CATEGORICAL_OPTIONS["Online Security"],
    "online_backup": MODEL_CATEGORICAL_OPTIONS["Online Backup"],
    "device_protection_plan": MODEL_CATEGORICAL_OPTIONS[
        "Device Protection Plan"
    ],
    "premium_tech_support": MODEL_CATEGORICAL_OPTIONS[
        "Premium Tech Support"
    ],
    "streaming_tv": MODEL_CATEGORICAL_OPTIONS["Streaming TV"],
    "streaming_movies": MODEL_CATEGORICAL_OPTIONS["Streaming Movies"],
    "streaming_music": MODEL_CATEGORICAL_OPTIONS["Streaming Music"],
    "unlimited_data": MODEL_CATEGORICAL_OPTIONS["Unlimited Data"],
    "contract": MODEL_CATEGORICAL_OPTIONS["Contract"],
    "paperless_billing": MODEL_CATEGORICAL_OPTIONS["Paperless Billing"],
    "payment_method": MODEL_CATEGORICAL_OPTIONS["Payment Method"],
}

NUMERIC_FEATURES = (
    "Age",
    "Number of Dependents",
    "Number of Referrals",
    "Monthly Charge",
)

INTEGER_FEATURES = (
    "Age",
    "Number of Dependents",
    "Number of Referrals",
)

NUMERIC_FEATURE_BOUNDS = {
    "Age": (19, 80),
    "Number of Dependents": (0, 9),
    "Number of Referrals": (0, 11),
    "Monthly Charge": (-10.0, 118.75),
}


def validate_custom_feature_columns(columns: Iterable[str]) -> None:
    if tuple(columns) != CUSTOM_MODEL_FEATURES:
        raise ValueError(
            "Features do not match the custom model schema. "
            f"Expected {list(CUSTOM_MODEL_FEATURES)}, "
            f"received {list(columns)}."
        )


def validate_customer_features(
    customer_data: Mapping[str, object],
) -> dict:
    """Validate direct prediction inputs and return them in model order."""
    expected = set(CUSTOM_MODEL_FEATURES)
    actual = set(customer_data)
    missing = expected - actual
    extra = actual - expected

    if missing or extra:
        raise ValueError(
            "Customer features do not match the custom model schema. "
            f"Missing: {sorted(missing)}; extra: {sorted(extra)}."
        )

    ordered = {}
    for feature in CUSTOM_MODEL_FEATURES:
        value = customer_data[feature]

        if feature in MODEL_CATEGORICAL_OPTIONS:
            if not isinstance(value, str) or value not in (
                MODEL_CATEGORICAL_OPTIONS[feature]
            ):
                raise ValueError(
                    f"Unsupported value for {feature}: {value!r}."
                )
        else:
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(
                    f"{feature} must be a finite numeric value."
                )
            try:
                finite = math.isfinite(float(value))
            except (OverflowError, ValueError):
                finite = False
            if not finite:
                raise ValueError(
                    f"{feature} must be a finite numeric value."
                )
            if feature in INTEGER_FEATURES and not isinstance(
                value, Integral
            ):
                raise ValueError(f"{feature} must be an integer.")
            minimum, maximum = NUMERIC_FEATURE_BOUNDS[feature]
            if not minimum <= value <= maximum:
                raise ValueError(
                    f"{feature} must be between {minimum} and {maximum}."
                )

        ordered[feature] = value

    if ordered["Phone Service"] == "No":
        if ordered["Multiple Lines"] != "No Phone Service":
            raise ValueError(
                "Multiple Lines must be 'No Phone Service' when "
                "Phone Service is 'No'."
            )
    elif ordered["Multiple Lines"] == "No Phone Service":
        raise ValueError(
            "Multiple Lines cannot be 'No Phone Service' when "
            "Phone Service is 'Yes'."
        )

    internet_service_fields = (
        "Internet Type",
        "Online Security",
        "Online Backup",
        "Device Protection Plan",
        "Premium Tech Support",
        "Streaming TV",
        "Streaming Movies",
        "Streaming Music",
        "Unlimited Data",
    )
    if ordered["Internet Service"] == "No":
        invalid_fields = [
            feature
            for feature in internet_service_fields
            if ordered[feature] != "No Internet Service"
        ]
        if invalid_fields:
            raise ValueError(
                "Internet Service is 'No'; these fields must use "
                f"'No Internet Service': {invalid_fields}."
            )
    else:
        invalid_fields = [
            feature
            for feature in internet_service_fields
            if ordered[feature] == "No Internet Service"
        ]
        if invalid_fields:
            raise ValueError(
                "Internet Service is 'Yes'; 'No Internet Service' "
                f"is unsupported for these fields: {invalid_fields}."
            )

    return ordered
