
import streamlit as st
import pandas as pd
from openai import OpenAI
from datetime import date, timedelta
from io import StringIO

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Medicine Availability AI Tracker",
    page_icon="💊",
    layout="wide"
)

st.title("💊 Medicine Availability AI Tracker")
st.caption(
    "Medicine stock management, expiry monitoring and "
    "NVIDIA-powered inventory insights"
)

# ==================================================
# NVIDIA CONFIGURATION
# ==================================================

NVIDIA_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"

# ==================================================
# INVENTORY COLUMNS
# ==================================================

COLUMNS = [
    "Medicine Name",
    "Brand",
    "Strength",
    "Dosage Form",
    "Batch Number",
    "Expiry Date",
    "Available Quantity",
    "Reorder Level",
    "Unit",
    "Location",
    "Supplier"
]


def empty_inventory():
    return pd.DataFrame(columns=COLUMNS)


if "inventory" not in st.session_state:
    st.session_state.inventory = empty_inventory()

if "ai_report" not in st.session_state:
    st.session_state.ai_report = ""


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def prepare_inventory(df):

    df = df.copy()

    for column in COLUMNS:
        if column not in df.columns:
            df[column] = ""

    df = df[COLUMNS]

    # Clean text fields
    text_columns = [
        "Medicine Name", "Brand", "Strength",
        "Dosage Form", "Batch Number", "Expiry Date",
        "Unit", "Location", "Supplier"
    ]

    for column in text_columns:
        df[column] = df[column].fillna("").astype(str).str.strip()

    # Clean numeric fields
    for column in ["Available Quantity", "Reorder Level"]:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        ).fillna(0)

        df[column] = df[column].clip(lower=0)

    return df.reset_index(drop=True)


def inventory_status(row):

    quantity = row["Available Quantity"]
    reorder = row["Reorder Level"]

    if quantity <= 0:
        return "Out of Stock"

    if quantity <= reorder:
        return "Low Stock"

    return "Available"


def expiry_status(expiry_value):

    expiry = pd.to_datetime(
        expiry_value, errors="coerce"
    )

    if pd.isna(expiry):
        return "Date Not Set"

    expiry_date = expiry.date()
    today = date.today()

    if expiry_date < today:
        return "Expired"

    if expiry_date <= today + timedelta(days=90):
        return "Expiring Soon"

    return "Valid"


def get_inventory_summary(df):

    if df.empty:
        return {
            "total_records": 0,
            "out_of_stock": 0,
            "low_stock": 0,
            "expiring_soon": 0,
            "expired": 0
        }

    stock_status = df.apply(inventory_status, axis=1)
    expiry_statuses = df["Expiry Date"].apply(expiry_status)

    return {
        "total_records": len(df),
        "out_of_stock": int((stock_status == "Out of Stock").sum()),
        "low_stock": int((stock_status == "Low Stock").sum()),
        "expiring_soon": int(
            (expiry_statuses == "Expiring Soon").sum()
        ),
        "expired": int((expiry_statuses == "Expired").sum())
    }


# ==================================================
# NVIDIA AI REPORT
# ==================================================

def generate_ai_report(df):

    api_key = st.secrets["NVIDIA_API_KEY"]

    client = OpenAI(
        base_url="https://integrate.api.nvidia.com/v1",
        api_key=api_key,
        timeout=90.0,
        max_retries=2
    )

    report_data = df.copy()

    report_data["Stock Status"] = report_data.apply(
        inventory_status, axis=1
    )

    report_data["Expiry Status"] = report_data[
        "Expiry Date"
    ].apply(expiry_status)

    # Keep the prompt manageable
    report_data = report_data.head(100)

    inventory_csv = report_data.to_csv(index=False)

    prompt = f"""
You are an inventory analysis assistant for a medicine store.

Analyze the following medicine inventory records.

INVENTORY DATA:
{inventory_csv}

Prepare a professional report with these sections:

1. Overall Inventory Summary
2. Medicines Currently Available
3. Low Stock Medicines
4. Out of Stock Medicines
5. Medicines Expiring Within 90 Days
6. Expired Medicine Batches
7. Inventory Management Observations
8. Suggested Stock Monitoring Priorities

IMPORTANT SAFETY RULES:

- Use only the inventory information supplied.
- Do not invent stock quantities, batch numbers or expiry dates.
- Do not recommend medicine substitutions.
- Do not suggest dosage, treatment or prescription changes.
- Do not make clinical recommendations.
- Never suggest selling or dispensing expired medicines.
- Clearly distinguish expired medicines from medicines nearing expiry.
- Treat this as an inventory-management report, not medical advice.
- If the inventory contains more than 100 records, mention that
  the analysis covers only the first 100 records.
- If a value is missing, state that it was not provided.

Use clear headings and concise business language.
"""

    response = client.chat.completions.create(
        model=NVIDIA_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a careful medicine inventory "
                    "and stock management analysis assistant. "
                    "Never provide clinical or treatment advice."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.3,
        max_tokens=1500,
        stream=False,
        extra_body={
            "chat_template_kwargs": {
                "enable_thinking": False
            }
        }
    )

    return response.choices[0].message.content


# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.title("💊 Medicine Tracker")

page = st.sidebar.radio(
    "Select Section",
    [
        "Dashboard",
        "Add Medicine",
        "Manage Inventory",
        "AI Inventory Report",
        "Import / Export"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Inventory data is stored in the current Streamlit session. "
    "Export your records to CSV to keep a copy."
)


# ==================================================
# DASHBOARD
# ==================================================

if page == "Dashboard":

    st.subheader("📊 Medicine Inventory Dashboard")

    df = prepare_inventory(st.session_state.inventory)
    summary = get_inventory_summary(df)

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Total Medicine Records",
        summary["total_records"]
    )

    c2.metric(
        "Low Stock",
        summary["low_stock"]
    )

    c3.metric(
        "Out of Stock",
        summary["out_of_stock"]
    )

    c4, c5 = st.columns(2)

    c4.metric(
        "Expiring Within 90 Days",
        summary["expiring_soon"]
    )

    c5.metric(
        "Expired Batches",
        summary["expired"]
    )

    st.divider()

    if df.empty:

        st.info(
            "No medicine records available. "
            "Go to Add Medicine to enter your first record."
        )

    else:

        dashboard_df = df.copy()

        dashboard_df["Stock Status"] = dashboard_df.apply(
            inventory_status, axis=1
        )

        dashboard_df["Expiry Status"] = dashboard_df[
            "Expiry Date"
        ].apply(expiry_status)

        st.subheader("⚠️ Medicines Requiring Attention")

        attention_df = dashboard_df[
            dashboard_df["Stock Status"].isin(
                ["Low Stock", "Out of Stock"]
            )
            |
            dashboard_df["Expiry Status"].isin(
                ["Expiring Soon", "Expired"]
            )
        ]

        if attention_df.empty:
            st.success("No stock or expiry alerts found.")

        else:
            st.dataframe(
                attention_df,
                use_container_width=True,
                hide_index=True
            )

        st.subheader("📋 Complete Inventory")

        st.dataframe(
            dashboard_df,
            use_container_width=True,
            hide_index=True
        )


# ==================================================
# ADD MEDICINE
# ==================================================

elif page == "Add Medicine":

    st.subheader("➕ Add New Medicine")

    with st.form("add_medicine_form"):

        col1, col2 = st.columns(2)

        with col1:

            medicine_name = st.text_input("Medicine Name *")
            brand = st.text_input("Brand Name")
            strength = st.text_input("Strength (e.g. 500 mg)")

            dosage_form = st.selectbox(
                "Dosage Form",
                [
                    "Tablet",
                    "Capsule",
                    "Syrup",
                    "Injection",
                    "Cream",
                    "Ointment",
                    "Drops",
                    "Inhaler",
                    "Other"
                ]
            )

            batch_number = st.text_input("Batch Number")

        with col2:

            expiry_date = st.date_input(
                "Expiry Date",
                value=date.today() + timedelta(days=365),
                min_value=date(2000, 1, 1)
            )

            available_quantity = st.number_input(
                "Available Quantity",
                min_value=0,
                step=1
            )

            reorder_level = st.number_input(
                "Reorder Level",
                min_value=0,
                step=1
            )

            unit = st.selectbox(
                "Unit",
                ["Strips", "Tablets", "Bottles", "Boxes", "Pieces", "Vials"]
            )

            location = st.text_input(
                "Store / Shelf Location"
            )

            supplier = st.text_input("Supplier Name")

        submitted = st.form_submit_button(
            "Save Medicine",
            type="primary"
        )

        if submitted:

            if not medicine_name.strip():
                st.error("Medicine Name is required.")

            else:

                new_record = {
                    "Medicine Name": medicine_name.strip(),
                    "Brand": brand.strip(),
                    "Strength": strength.strip(),
                    "Dosage Form": dosage_form,
                    "Batch Number": batch_number.strip(),
                    "Expiry Date": expiry_date.isoformat(),
                    "Available Quantity": available_quantity,
                    "Reorder Level": reorder_level,
                    "Unit": unit,
                    "Location": location.strip(),
                    "Supplier": supplier.strip()
                }

                current = st.session_state.inventory.copy()

                st.session_state.inventory = pd.concat(
                    [
                        current,
                        pd.DataFrame([new_record])
                    ],
                    ignore_index=True
                )

                st.session_state.ai_report = ""

                st.success(
                    f"{medicine_name} added successfully!"
                )


# ==================================================
# MANAGE INVENTORY
# ==================================================

elif page == "Manage Inventory":

    st.subheader("📝 Manage Medicine Inventory")

    df = prepare_inventory(st.session_state.inventory)

    if df.empty:

        st.info("No inventory records to edit.")

    else:

        search_text = st.text_input(
            "Search by medicine, brand, strength or batch"
        )

        if search_text.strip():

            mask = df.apply(
                lambda row: row.astype(str).str.contains(
                    search_text,
                    case=False,
                    na=False
                ).any(),
                axis=1
            )

            display_df = df[mask].copy()

        else:
            display_df = df.copy()

        st.caption(
            "Edit quantities, expiry dates and other fields below. "
            "Click Save Changes after editing."
        )

        edited_df = st.data_editor(
            display_df,
            use_container_width=True,
            hide_index=True,
            num_rows="dynamic",
            key="inventory_editor"
        )

        if st.button("💾 Save Changes", type="primary"):

            # Update only the displayed records while retaining
            # records excluded by the search.
            if search_text.strip():

                remaining = df[~df.index.isin(display_df.index)]

                updated = pd.concat(
                    [remaining, edited_df],
                    ignore_index=True
                )

            else:
                updated = edited_df

            st.session_state.inventory = prepare_inventory(updated)
            st.session_state.ai_report = ""

            st.success("Inventory updated successfully.")

        st.divider()

        if st.button("🗑️ Clear Entire Inventory"):

            st.session_state.inventory = empty_inventory()
            st.session_state.ai_report = ""
            st.rerun()


# ==================================================
# AI INVENTORY REPORT
# ==================================================

elif page == "AI Inventory Report":

    st.subheader("🤖 NVIDIA AI Inventory Analysis")

    df = prepare_inventory(st.session_state.inventory)

    if df.empty:

        st.warning(
            "Please add or import medicine records before "
            "generating an AI report."
        )

    else:

        st.write(
            "NVIDIA AI will review stock levels, reorder alerts "
            "and expiry information."
        )

        if st.button(
            "Generate AI Inventory Report",
            type="primary"
        ):

            try:

                with st.spinner(
                    "NVIDIA AI is analysing your inventory..."
                ):

                    report = generate_ai_report(df)

                    st.session_state.ai_report = report

            except Exception as e:

                st.error(f"NVIDIA API error: {e}")

        if st.session_state.ai_report:

            st.markdown(st.session_state.ai_report)

            st.download_button(
                "📥 Download AI Report",
                data=st.session_state.ai_report,
                file_name="Medicine_Inventory_AI_Report.txt",
                mime="text/plain"
            )


# ==================================================
# IMPORT / EXPORT
# ==================================================

elif page == "Import / Export":

    st.subheader("📁 Import and Export Inventory")

    df = prepare_inventory(st.session_state.inventory)

    st.markdown("### Download Current Inventory")

    st.download_button(
        "📥 Download Inventory CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="Medicine_Inventory.csv",
        mime="text/csv"
    )

    st.divider()

    st.markdown("### Import Inventory CSV")

    st.caption(
        "Your CSV should contain the same column names "
        "as the inventory table."
    )

    st.code(",".join(COLUMNS), language="text")

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"]
    )

    import_mode = st.radio(
        "Import method",
        [
            "Replace existing inventory",
            "Append to existing inventory"
        ]
    )

    if uploaded_file is not None:

        try:

            uploaded_df = pd.read_csv(uploaded_file)
            uploaded_df = prepare_inventory(uploaded_df)

            st.write("Preview imported records:")

            st.dataframe(
                uploaded_df.head(10),
                use_container_width=True,
                hide_index=True
            )

            if st.button(
                "Import Inventory",
                type="primary"
            ):

                if import_mode == "Replace existing inventory":

                    final_df = uploaded_df

                else:

                    final_df = pd.concat(
                        [
                            df,
                            uploaded_df
                        ],
                        ignore_index=True
                    )

                st.session_state.inventory = prepare_inventory(
                    final_df
                )

                st.session_state.ai_report = ""

                st.success(
                    f"Imported {len(uploaded_df)} medicine records."
                )

        except Exception as e:

            st.error(f"Unable to import CSV: {e}")


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "Medicine Availability AI Tracker | "
    "Powered by Streamlit and NVIDIA Nemotron. "
    "This application tracks user-entered inventory only. "
    "It does not verify pharmacy availability or provide "
    "medical advice."
)
