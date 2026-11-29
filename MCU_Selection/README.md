# MCU selection

Candidate processors for the smart camera node. **The target device is not chosen yet**; STM32N6 and GAP9 mentions in
other documents are working assumptions, not a decision.

Selection principle (supervisor guidance, Nov 2026): rank candidates on metrics, including cost; do not exclude a
device such as an MPU because of its class. The working hypothesis is many low-cost smart sensors per vehicle, so a
costlier MPU may still lose on cost per node.

| File | Content |
|---|---|
| `MCU_Selection_Matrix.xlsx` | comparison matrix of the candidates |
| `Smart_node_Alif_Ensemble_E8.docx` | node concept on the Alif Ensemble E8 |
| `Smart_node_Infineon_PSOC_Edge_E84.docx` | node concept on the Infineon PSOC Edge E84 |
| `Smart_node_NXP_iMX93.docx` | node concept on the NXP i.MX 93 (MPU) |
