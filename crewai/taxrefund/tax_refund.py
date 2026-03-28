import os
from crewai import Agent, Task, Crew
from crewai_tools import FileReadTool, DirectoryReadTool
from datetime import datetime

os.environ["OPENAI_API_KEY"] = "REDACTED-OPENAI-API-KEY"

# ======================================================
# פרטי הנישום - עדכן לפי הצורך
# ======================================================
taxpayer_info = {
    "name": "ישראל ישראלי",
    "id_number": "123456789",
    "birth_date": "1965-04-15",
    "address": "רחוב הרצל 1, תל אביב",
    "phone": "050-1234567",
    "email": "israel@example.com",
    "tax_years": [2022, 2023],
    "marital_status": "נשוי",
    "num_children": 2,
}

birth_year = int(taxpayer_info["birth_date"].split("-")[0])
current_year = datetime.now().year
age = current_year - birth_year
taxpayer_info["age"] = age

print(f"👤 נישום: {taxpayer_info['name']}")
print(f"🎂 גיל: {age} שנים")
print(f"📅 שנות מס לבדיקה: {taxpayer_info['tax_years']}")

# ======================================================
# נתוני מסמכים לדוגמה (סימולציה של קבצים שנקראו)
# ======================================================
sample_documents = """
=== מסמך 1: אישור שנתי ממעסיק (PDF) - שנת 2023 ===
מעסיק: חברת הייטק בע"מ
תקופת העסקה: ינואר 2023 - דצמבר 2023 (12 חודשים)
שכר ברוטו שנתי: 240,000 ₪
מס הכנסה שנוכה במקור: 52,000 ₪
ביטוח לאומי עובד: 8,400 ₪
קרן פנסיה עובד: 16,800 ₪
קרן פנסיה מעסיק: 26,400 ₪

=== מסמך 2: אישור שנתי ממעסיק (PDF) - שנת 2022 ===
מעסיק: חברת הייטק בע"מ
תקופת העסקה: ינואר 2022 - דצמבר 2022 (12 חודשים)
שכר ברוטו שנתי: 210,000 ₪
מס הכנסה שנוכה במקור: 43,000 ₪
ביטוח לאומי עובד: 7,350 ₪
קרן פנסיה עובד: 14,700 ₪
קרן פנסיה מעסיק: 23,100 ₪

=== מסמך 3: אישור תרומות (CSV) ===
שנה,ארגון,סכום
2023,עמותת ידידים,3,500
2023,קרן חירום,2,000
2022,עמותת ידידים,3,000

=== מסמך 4: אישור הוצאות אקדמיות (PDF) ===
שנת 2023: שכר לימוד - 12,000 ₪
שנת 2022: שכר לימוד - 11,000 ₪

=== מסמך 5: אישור קרן השתלמות (Excel) ===
2023 - הפקדת עובד: 9,000 ₪ | הפקדת מעסיק: 18,000 ₪
2022 - הפקדת עובד: 7,875 ₪ | הפקדת מעסיק: 15,750 ₪

=== מסמך 6: הכנסות מריבית (דוח בנקאי PDF) ===
2023 - ריבית מפיקדונות: 4,200 ₪ | מס שנוכה (15%): 630 ₪
2022 - ריבית מפיקדונות: 2,800 ₪ | מס שנוכה (15%): 420 ₪
"""

print("\n📁 מסמכים לעיבוד:")
print("  • אישורים שנתיים ממעסיק: 2 קבצים (PDF)")
print("  • אישור תרומות: 1 קובץ (CSV)")
print("  • אישור הוצאות אקדמיות: 1 קובץ (PDF)")
print("  • אישור קרן השתלמות: 1 קובץ (Excel)")
print("  • דוח בנקאי: 1 קובץ (PDF)")

# ======================================================
# סוכן 1: קורא ומזהה קבצים
# ======================================================
file_reader_agent = Agent(
    role="Document Intelligence Specialist",
    goal=(
        "Read, identify, and extract structured financial data from documents "
        "of all types: PDF, Excel, CSV, images, and text files"
    ),
    backstory=(
        "You are Tamar, a meticulous document analyst with 15 years of experience "
        "in Israeli financial institutions. You can read any document format and "
        "identify its type instantly. You know the difference between a pay slip, "
        "an annual employer statement (טופס 106), a bank statement, a donation receipt, "
        "a pension fund report, and an academic fee receipt. "
        "You extract EVERY number with obsessive accuracy — you never miss a shekel. "
        "For each document you process, you clearly state: the document type, "
        "the tax year it belongs to, and all financial figures found within it."
    ),
    verbose=True,
)

# ======================================================
# סוכן 2: מומחה מיסים
# ======================================================
tax_expert_agent = Agent(
    role="Israeli Tax Law Expert & CPA",
    goal=(
        "Analyze extracted financial data, apply Israeli tax law including age-based "
        "credits, organize data by year and income category, and calculate the "
        "maximum tax refund the taxpayer is entitled to"
    ),
    backstory=(
        "You are David, a senior CPA and tax attorney with 25 years of specialization "
        "in Israeli income tax law (פקודת מס הכנסה). "
        "You know every clause of the Income Tax Ordinance by heart. "
        "You are an expert in: "
        "(1) Credit points (נקודות זיכוי) - including age-based credits for those over 16, "
        "    additional credits for residents, married women, children, academic degrees, and more. "
        "(2) Deductible expenses - pension contributions (סעיף 47), life insurance, "
        "    academic tuition, donations to approved institutions (סעיף 46), "
        "    disability expenses, and continuing education. "
        "(3) Tax brackets for each tax year and the applicable marginal rates. "
        "(4) Income types - employment income, self-employment, passive income "
        "    (interest, dividends, rental), and capital gains. "
        "(5) Special benefits for senior citizens (over 60 and over 67). "
        "You organize all data meticulously by year and produce a clear calculation "
        "showing exactly why and how much refund is owed."
    ),
    verbose=True,
)

# ======================================================
# סוכן 3: ממלא טופס 135
# ======================================================
form_filler_agent = Agent(
    role="Tax Form 135 Specialist",
    goal=(
        "Prepare a complete, accurate, and ready-to-submit Form 135 "
        "(Israeli Tax Authority annual tax return for refund) based on "
        "the analyzed tax data"
    ),
    backstory=(
        "You are Michal, a certified tax preparer who has filed over 10,000 "
        "Form 135 submissions to the Israeli Tax Authority (רשות המיסים). "
        "You know every field of Form 135 — Part A through Part H — by number and name. "
        "You understand the difference between Box 158 (gross salary) and Box 042 (tax withheld), "
        "between 'הכנסה מעבודה' and 'הכנסה מריבית'. "
        "You always check: marital status, number of children, age of taxpayer "
        "(critical for credit point calculation), and all supporting documents. "
        "You present the completed form in a clear, structured format that mirrors "
        "the actual Israeli Tax Authority form, and you explain every line you fill in."
    ),
    verbose=True,
)

print("\n✅ שלושת הסוכנים נוצרו בהצלחה!")
print(f"   📂 סוכן 1: {file_reader_agent.role}")
print(f"   ⚖️  סוכן 2: {tax_expert_agent.role}")
print(f"   📝 סוכן 3: {form_filler_agent.role}")

# ======================================================
# משימה 1: קריאה וחילוץ נתונים ממסמכים
# ======================================================
extract_documents_task = Task(
    description=f"""
    אתה מקבל את המסמכים הבאים עבור {taxpayer_info['name']} (גיל {taxpayer_info['age']}).
    קרא, זהה, וחלץ את כל הנתונים הפיננסיים הרלוונטיים.

    המסמכים:
    {sample_documents}

    עבור כל מסמך שאתה מעבד:
    1. ציין את סוג המסמך (אישור שנתי, תלוש, דוח בנק, קבלה וכד')
    2. ציין את שנת המס הרלוונטית
    3. חלץ את כל הסכומים הכספיים עם תיאור ברור לכל סכום
    4. ציין האם המסמך מהוסמך/חוקי (תקין / חסר / חשוד)
    5. רשום אם חסרים מסמכים שסביר שהיו צריכים להיות

    בסיום הצג סיכום מובנה של כל הנתונים ממוינים לפי שנה.
    """,
    expected_output="""
    דוח מובנה המכיל:
    - רשימת מסמכים שעובדו עם סוג וסטטוס כל אחד
    - טבלת נתונים פיננסיים לכל שנת מס בנפרד
    - כל הכנסות, ניכויים ומסים שנוכו - עם פירוט מלא
    - רשימת מסמכים חסרים (אם יש)
    """,
    agent=file_reader_agent,
)

# ======================================================
# משימה 2: ניתוח מס וחישוב זכאות להחזר
# ======================================================
tax_analysis_task = Task(
    description=f"""
    קבל את הנתונים שחולצו ממסמכי {taxpayer_info['name']}.

    פרטי הנישום:
    - שם: {taxpayer_info['name']}
    - גיל: {taxpayer_info['age']} שנים
    - מצב משפחתי: {taxpayer_info['marital_status']}
    - מספר ילדים: {taxpayer_info['num_children']}
    - שנות המס לבדיקה: {taxpayer_info['tax_years']}

    בצע ניתוח מס מלא:

    א. חשב נקודות זיכוי:
       - נקודות בסיס (2.25 נקודות)
       - זיכוי לפי גיל (האם מעל 60? מעל 67?)
       - זיכוי בגין ילדים (לפי גיל כל ילד)
       - זיכוי לבן/בת זוג עובד/ת
       - זיכוי בגין תרומות (סעיף 46)
       - כל זיכוי אחר שמגיע לפי הנתונים

    ב. חשב הכנסה חייבת לכל שנה:
       - הכנסה מעבודה (ברוטו)
       - ניכוי לפנסיה (סעיף 47)
       - ניכוי לקרן השתלמות
       - ניכוי שכר לימוד
       - סך הכנסה חייבת

    ג. חשב מס לתשלום לפי מדרגות המס של כל שנה

    ד. חשב מס ששולם בפועל (נוכה במקור)

    ה. חשב החזר מס לכל שנה:
       מס ששולם - מס לתשלום = החזר מס

    IMPORTANT: התחשב בגיל הנישום ({taxpayer_info['age']}) בחישוב נקודות הזיכוי.
    אם הגיל מעל 60 - יש זיכויים מיוחדים. אם מעל 67 - יש הקלות נוספות.
    """,
    expected_output="""
    ניתוח מס מלא הכולל:
    - טבלת נקודות זיכוי מפורטת עם הסבר לכל זיכוי
    - חישוב הכנסה חייבת לכל שנת מס
    - חישוב מס תיאורטי לפי מדרגות
    - השוואה למס שנוכה בפועל
    - סכום החזר מס לכל שנה ובסך הכל
    - הסבר מלא לכל ניכוי וזיכוי שהופעל
    """,
    agent=tax_expert_agent,
    context=[extract_documents_task],
)

# ======================================================
# משימה 3: מילוי טופס 135
# ======================================================
fill_form_135_task = Task(
    description=f"""
    בהתבסס על ניתוח המס, מלא את טופס 135 של רשות המיסים עבור {taxpayer_info['name']}.

    פרטי הנישום:
    - שם: {taxpayer_info['name']}
    - מספר זהות: {taxpayer_info['id_number']}
    - תאריך לידה: {taxpayer_info['birth_date']}
    - גיל: {taxpayer_info['age']} שנים
    - כתובת: {taxpayer_info['address']}
    - טלפון: {taxpayer_info['phone']}
    - מצב משפחתי: {taxpayer_info['marital_status']}
    - מספר ילדים: {taxpayer_info['num_children']}

    הצג את הטופס במבנה הבא (לכל שנת מס בנפרד):

    חלק א' - פרטי הנישום
    חלק ב' - הכנסות מעבודה (שדה 158, שדה 042 וכד')
    חלק ג' - הכנסות אחרות (ריבית, דיבידנד, שכירות)
    חלק ד' - ניכויים מותרים (פנסיה, קה"ש, תרומות, שכ"ל)
    חלק ה' - חישוב ההכנסה החייבת
    חלק ו' - חישוב המס ונקודות הזיכוי
    חלק ז' - מס ששולם ומס לחזר
    חלק ח' - פרטי בנק לזיכוי ההחזר

    בסיום הטופס הוסף:
    1. סיכום תהליך עבודה שלב אחר שלב - מה עשה כל סוכן ואיך
    2. רשימת מסמכים שיש לצרף לטופס
    3. המלצות להגשה (דרך פקיד השומה / הגשה אלקטרונית)
    4. אזהרות ונקודות לתשומת לב

    IMPORTANT: ודא שהגיל של הנישום ({taxpayer_info['age']}) מופיע בטופס ומשפיע
    על חישוב נקודות הזיכוי. הסבר מדוע גילו רלוונטי.
    """,
    expected_output="""
    טופס 135 מלא ומוכן להגשה הכולל:
    - כל חלקי הטופס ממולאים עם הנתונים האמיתיים
    - הסבר לכל שדה שמולא
    - סיכום תהליך העבודה עם פירוט כל השלבים
    - רשימת מסמכים להגשה
    - המלצות פרקטיות להגשה לרשות המיסים
    """,
    agent=form_filler_agent,
    context=[extract_documents_task, tax_analysis_task],
)

print("\n✅ שלוש המשימות נוצרו בהצלחה!")
print("   📂 משימה 1: חילוץ נתונים ממסמכים")
print("   ⚖️  משימה 2: ניתוח מס וחישוב זכאות")
print("   📝 משימה 3: מילוי טופס 135")

# ======================================================
# הרכבת הצוות והפעלת התהליך
# ======================================================
tax_refund_crew = Crew(
    agents=[file_reader_agent, tax_expert_agent, form_filler_agent],
    tasks=[extract_documents_task, tax_analysis_task, fill_form_135_task],
    verbose=True,
)

print("\n🚀 מפעיל תהליך עיבוד מס...")
print(f"👤 נישום: {taxpayer_info['name']} | גיל: {taxpayer_info['age']} | שנים: {taxpayer_info['tax_years']}")
print("=" * 60)

result = tax_refund_crew.kickoff()

print("\n" + "=" * 60)
print("📄 טופס 135 - תוצאה סופית:")
print("=" * 60)
print(result)
