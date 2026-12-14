"""Synthetic, test-only documents shaped like the real customer collection (no real customer data)."""
from __future__ import annotations

from typing import Any

from bson import ObjectId

PROJECT = "TEST PROJECT (T-1)"
ROW_HOUSES = "TEST ROW HOUSES (T-2)"  # like RHYTHM: no floor recorded, plain unit numbers


def customer_doc(sale_id: int, unit: str, floor: str, mobile: str, *, name: str = "Test Customer",
                 building: str = "A", project: str = PROJECT, receipts: list[dict[str, Any]] | None = None,
                 demands: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    receipts = receipts if receipts is not None else [
        {"Receipt_No": f"{sale_id}01", "Receipt_Date": "10 Jan 2024", "Amount": 100000.0, "Payment_Instrument": "NEFT",
         "Bank_Name": "Test Bank", "Cheque_date": "09 Jan 2024", "Cheque_no": "SECRET-CHQ", "Narration": "Booking amount",
         "TDS_Amt": 0.0},
        {"Receipt_No": f"{sale_id}02", "Receipt_Date": "15 Feb 2024", "Amount": 250000.0, "Payment_Instrument": "RTGS",
         "Bank_Name": "Test Bank", "Cheque_date": "14 Feb 2024", "Cheque_no": "SECRET-CHQ", "Narration": "Plinth slab",
         "TDS_Amt": 2500.0},
        {"Receipt_No": f"{sale_id}03", "Receipt_Date": "20 Mar 2024", "Amount": 300000.0, "Payment_Instrument": "Cheque",
         "Bank_Name": "Other Bank", "Cheque_date": "18 Mar 2024", "Cheque_no": "SECRET-CHQ", "Narration": "First slab",
         "TDS_Amt": 0.0},
    ]
    demands = demands if demands is not None else [
        {"Demand_No": f"{sale_id}9", "Demand_Date": "01 Feb 2024", "Due_Date": "15 Feb 2024", "Amount": 500000.0,
         "GST": 25000.0, "Remarks": "Plinth", "Payment_Schedule_No": 2, "Payment_Schedule_Date": "01 Feb 2024",
         "FileId": 1, "Demand_Letter_File_Path": None},
    ]
    schedules = [
        {"PaymentScheduleNo": i, "Schedule_Desc": "Agreement Value", "Remarks": f"Stage {i}", "Amount": 100000.0 * i,
         "GST": 5000.0 * i, "Percent": 0, "Payment_Schedule_Date": f"0{i} Jan 2024", "Due_Date": f"1{i} Jan 2024",
         "Demand_Date": ""}
        for i in range(1, 5)
    ] + [{"PaymentScheduleNo": 9, "Schedule_Desc": "Other Charges", "Remarks": "Maintenance", "Amount": 50000.0,
          "GST": 9000.0, "Percent": 0, "Payment_Schedule_Date": "01 Jan 2025", "Due_Date": "15 Jan 2025", "Demand_Date": ""}]
    return {
        "_id": ObjectId(),
        "ProjectId": 0, "ProjectName": project, "BuildingId": 0, "BuildingName": building, "WingName": "",
        "FloorId": 0, "FloorName": floor, "UnitName": unit, "SaleId": sale_id, "CustomerName": name,
        "CustomerDetails": {
            "SaleId": sale_id, "CustomerId": sale_id + 1, "UnitId": sale_id + 2, "CustomerName": name,
            "Unit_Name": unit, "MobileNo": mobile, "Email": f"user{sale_id}@example.com", "Booked_On": "01 Jan 2024",
            "Final_Booking_Amount": 2000000.0, "BuildNo": None, "UserName": "secret-user", "Password": "secret-pass",
            "booking_amount_breakup": [
                {"Id": 1, "SaleId": sale_id, "Amount_Title": "Agreement Value ", "Amount_Value": 1800000.0},
                {"Id": 2, "SaleId": sale_id, "Amount_Title": "Stamp-Duty", "Amount_Value": 120000.0},
                {"Id": 3, "SaleId": sale_id, "Amount_Title": "Registration", "Amount_Value": 30000.0},
            ],
            "payment_schdules": schedules,
            "receipts": receipts,
            "Demands": demands,
            "customer_documents": [{"DocTitle": "Allotment Letter", "FileId": -1}],
        },
    }


DOCS = [
    customer_doc(5001, "A-101", "01st Floor", "9000000001", name="Alice Test"),
    customer_doc(5002, "A-102", "01st Floor", "9000000002", name="Bob Test"),
    customer_doc(5003, "A-201", "02nd Floor", "9000000003", name="Carol Test", demands=[]),
    # two accounts on one unit: login must ask for an extra detail
    customer_doc(5004, "A-202", "02nd Floor", "9000000004", name="Dan Test"),
    customer_doc(5005, "A-202", "02nd Floor", "9000000005", name="Eve Test"),
    # row houses: FloorName "" (as in the RHYTHM projects), plain unit numbers
    customer_doc(6001, "2", "", "9000000012", name="Ravi Test", project=ROW_HOUSES, building="Row Houses"),
    customer_doc(6002, "10", "", "9000000013", name="Sita Test", project=ROW_HOUSES, building="Row Houses"),
    customer_doc(6003, "1", "", "9000000014", name="Om Test", project=ROW_HOUSES, building="Row Houses"),
]
