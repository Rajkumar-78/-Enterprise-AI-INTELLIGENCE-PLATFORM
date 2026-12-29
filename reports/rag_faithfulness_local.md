# Local RAG Faithfulness Evaluation

- Evaluation type: local_llm_judge_faithfulness
- Evaluator model: llama3.2
- Questions: 30
- Evaluated successfully: 30
- Failed: 0
- Scored answers: 23
- Abstentions: 7
- Abstention rate: 0.233
- Average faithfulness (non-abstained): 0.995
- Target: 0.85
- Target met: Yes

**Note:** Local LLM-judge estimate, not an official RAGAS metric. Abstentions are reported separately and excluded from factual-claim scoring.

## Individual results

### What travel class should employees book for domestic trips?
- Faithfulness: 1.000
- Generation: local_ollama_grounded
- Claims supported: 1/1
- Sources: policy_01_travel_policy.txt, policy_10_expense_policy.txt, policy_04_data_privacy_policy.txt, vendor_onboarding_guide.docx, procurement_approval_matrix.json

### Who must approve international employee travel?
- Faithfulness: 1.000
- Generation: local_ollama_grounded
- Claims supported: 1/1
- Sources: policy_01_travel_policy.txt, policy_10_expense_policy.txt, vendor_onboarding_guide.docx, policy_04_data_privacy_policy.txt, policy_06_crm_update_procedure.txt

### How many business days are allowed for submitting travel receipts?
- Faithfulness: 1.000
- Generation: local_ollama_grounded
- Claims supported: 1/1
- Sources: policy_01_travel_policy.txt, policy_10_expense_policy.txt, policy_02_sales_report_guide.txt, policy_04_data_privacy_policy.txt, policy_03_customer_support_sla.txt

### Which source is used to prepare monthly sales reports?
- Faithfulness: 1.000
- Generation: local_ollama_grounded
- Claims supported: 1/1
- Sources: policy_02_sales_report_guide.txt, procurement_approval_matrix.json, policy_05_refund_policy.txt, policy_01_travel_policy.txt, policy_04_data_privacy_policy.txt

### Which dimensions are used to group revenue in monthly reports?
- Faithfulness: Not scored (abstention)
- Generation: local_ollama_grounded
- Claims supported: 0/0
- Sources: policy_02_sales_report_guide.txt, procurement_approval_matrix.json, policy_04_data_privacy_policy.txt, data_retention_schedule.csv, business_continuity_runbook.pdf

### Who validates sales report totals before publication?
- Faithfulness: 1.000
- Generation: local_ollama_grounded
- Claims supported: 1/1
- Sources: policy_02_sales_report_guide.txt, vendor_onboarding_guide.docx, policy_05_refund_policy.txt, policy_06_crm_update_procedure.txt, policy_04_data_privacy_policy.txt

### What is the initial response deadline for a priority one incident?
- Faithfulness: 1.000
- Generation: local_ollama_grounded
- Claims supported: 1/1
- Sources: policy_03_customer_support_sla.txt, policy_09_incident_response.txt, business_continuity_runbook.pdf, policy_01_travel_policy.txt, policy_10_expense_policy.txt

### When should normal priority tickets receive an initial response?
- Faithfulness: 1.000
- Generation: local_ollama_grounded
- Claims supported: 1/1
- Sources: policy_03_customer_support_sla.txt, policy_01_travel_policy.txt, policy_09_incident_response.txt, business_continuity_runbook.pdf, policy_05_refund_policy.txt

### How quickly must security incidents be escalated?
- Faithfulness: 1.000
- Generation: local_ollama_grounded
- Claims supported: 1/1
- Sources: policy_03_customer_support_sla.txt, policy_09_incident_response.txt, policy_04_data_privacy_policy.txt, business_continuity_runbook.pdf, policy_08_information_security_standard.txt

### When may employees access customer personal data?
- Faithfulness: 1.000
- Generation: local_ollama_grounded
- Claims supported: 1/1
- Sources: policy_04_data_privacy_policy.txt, policy_01_travel_policy.txt, policy_06_crm_update_procedure.txt, vendor_onboarding_guide.docx, policy_08_information_security_standard.txt

### Can employees share customer personal data in public channels?
- Faithfulness: Not scored (abstention)
- Generation: local_ollama_grounded
- Claims supported: 0/0
- Sources: policy_04_data_privacy_policy.txt, policy_06_crm_update_procedure.txt, policy_08_information_security_standard.txt, policy_01_travel_policy.txt, business_continuity_runbook.pdf

### Who should receive reports of suspected customer data exposure?
- Faithfulness: 1.000
- Generation: local_ollama_grounded
- Claims supported: 1/1
- Sources: policy_04_data_privacy_policy.txt, policy_03_customer_support_sla.txt, business_continuity_runbook.pdf, policy_02_sales_report_guide.txt, policy_06_crm_update_procedure.txt

### What information must a refund request contain?
- Faithfulness: 1.000
- Generation: local_ollama_grounded
- Claims supported: 1/1
- Sources: policy_05_refund_policy.txt, business_continuity_runbook.pdf, policy_02_sales_report_guide.txt, procurement_approval_matrix.json, policy_10_expense_policy.txt

### Which team verifies payment status for refund requests?
- Faithfulness: Not scored (abstention)
- Generation: local_ollama_grounded
- Claims supported: 0/0
- Sources: policy_05_refund_policy.txt, business_continuity_runbook.pdf, policy_02_sales_report_guide.txt, procurement_approval_matrix.json, vendor_onboarding_guide.docx

### Who reviews refunds that exceed the local approval threshold?
- Faithfulness: 1.000
- Generation: local_ollama_grounded
- Claims supported: 1/1
- Sources: policy_05_refund_policy.txt, procurement_approval_matrix.json, policy_02_sales_report_guide.txt, policy_10_expense_policy.txt, vendor_onboarding_guide.docx

### What must be true of customer record changes in the CRM?
- Faithfulness: 1.000
- Generation: local_ollama_grounded
- Claims supported: 1/1
- Sources: policy_06_crm_update_procedure.txt, business_continuity_runbook.pdf, policy_04_data_privacy_policy.txt, data_retention_schedule.csv, policy_09_incident_response.txt

### What should employees verify before updating a customer record?
- Faithfulness: 1.000
- Generation: local_ollama_grounded
- Claims supported: 1/1
- Sources: policy_06_crm_update_procedure.txt, policy_01_travel_policy.txt, vendor_onboarding_guide.docx, business_continuity_runbook.pdf, data_retention_schedule.csv

### Who must approve material customer account changes?
- Faithfulness: 1.000
- Generation: local_ollama_grounded
- Claims supported: 1/1
- Sources: policy_06_crm_update_procedure.txt, policy_04_data_privacy_policy.txt, policy_05_refund_policy.txt, policy_10_expense_policy.txt, vendor_onboarding_guide.docx

### What qualities should candidate evaluations follow?
- Faithfulness: 1.000
- Generation: local_ollama_grounded
- Claims supported: 1/1
- Sources: policy_07_hiring_evaluation_guidance.txt, vendor_onboarding_guide.docx, policy_01_travel_policy.txt, business_continuity_runbook.pdf, procurement_approval_matrix.json

### Who must review candidate evaluations?
- Faithfulness: Not scored (abstention)
- Generation: local_ollama_grounded
- Claims supported: 0/0
- Sources: policy_07_hiring_evaluation_guidance.txt, vendor_onboarding_guide.docx, policy_05_refund_policy.txt, business_continuity_runbook.pdf, procurement_approval_matrix.json

### Can an automated system make the final hiring decision or infer protected characteristics?
- Faithfulness: Not scored (abstention)
- Generation: local_ollama_grounded
- Claims supported: 0/0
- Sources: policy_07_hiring_evaluation_guidance.txt, vendor_onboarding_guide.docx, policy_08_information_security_standard.txt, policy_04_data_privacy_policy.txt, policy_03_customer_support_sla.txt

### Which authentication method does the information security standard require?
- Faithfulness: Not scored (abstention)
- Generation: local_ollama_grounded
- Claims supported: 0/0
- Sources: policy_08_information_security_standard.txt, policy_04_data_privacy_policy.txt, policy_03_customer_support_sla.txt, policy_09_incident_response.txt, business_continuity_runbook.pdf

### Should employees share passwords or API keys?
- Faithfulness: 1.000
- Generation: local_ollama_grounded
- Claims supported: 1/1
- Sources: policy_08_information_security_standard.txt, policy_01_travel_policy.txt, policy_04_data_privacy_policy.txt, policy_07_hiring_evaluation_guidance.txt, vendor_onboarding_guide.docx

### Where should suspicious links and unexpected access requests be reported?
- Faithfulness: 1.000
- Generation: local_ollama_grounded
- Claims supported: 1/1
- Sources: policy_08_information_security_standard.txt, vendor_onboarding_guide.docx, business_continuity_runbook.pdf, policy_04_data_privacy_policy.txt, policy_05_refund_policy.txt

### Which details should be recorded when an incident occurs?
- Faithfulness: 0.875
- Generation: local_ollama_grounded
- Claims supported: 7/8
- Sources: business_continuity_runbook.pdf, policy_09_incident_response.txt, policy_04_data_privacy_policy.txt, policy_03_customer_support_sla.txt, vendor_onboarding_guide.docx

### What should employees do with relevant logs during incident response?
- Faithfulness: 1.000
- Generation: local_ollama_grounded
- Claims supported: 1/1
- Sources: policy_09_incident_response.txt, business_continuity_runbook.pdf, policy_03_customer_support_sla.txt, policy_01_travel_policy.txt, policy_04_data_privacy_policy.txt

### Who should be notified about high-severity incidents?
- Faithfulness: 1.000
- Generation: local_ollama_grounded
- Claims supported: 1/1
- Sources: policy_09_incident_response.txt, policy_03_customer_support_sla.txt, business_continuity_runbook.pdf, policy_04_data_privacy_policy.txt, policy_01_travel_policy.txt

### What documentation must employees submit for expenses?
- Faithfulness: 1.000
- Generation: local_ollama_grounded
- Claims supported: 1/1
- Sources: policy_01_travel_policy.txt, policy_10_expense_policy.txt, vendor_onboarding_guide.docx, policy_04_data_privacy_policy.txt, policy_06_crm_update_procedure.txt

### What must expenses comply with regarding approvals?
- Faithfulness: 1.000
- Generation: local_ollama_grounded
- Claims supported: 1/1
- Sources: policy_10_expense_policy.txt, vendor_onboarding_guide.docx, policy_05_refund_policy.txt, policy_06_crm_update_procedure.txt, procurement_approval_matrix.json

### Which other policy must employees follow when submitting expenses?
- Faithfulness: Not scored (abstention)
- Generation: local_ollama_grounded
- Claims supported: 0/0
- Sources: policy_10_expense_policy.txt, policy_01_travel_policy.txt, vendor_onboarding_guide.docx, policy_05_refund_policy.txt, policy_04_data_privacy_policy.txt

