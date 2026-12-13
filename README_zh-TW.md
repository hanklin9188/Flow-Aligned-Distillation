# Flow-Aligned Distillation

## 結構壓縮下，幾何感知且受預算限制的計算恢復

[閱讀論文 PDF](paper/icml_final2.pdf) · [直接下載](https://github.com/hanklin9188/Flow-Aligned-Distillation/raw/refs/heads/main/paper/icml_final2.pdf) · [LaTeX ZIP](paper/ICML2027_FAD_sources.zip) · [English](README.md) · [方法](docs/METHOD.md) · [結果](docs/RESULTS.md) · [重現指南](REPRODUCIBILITY.md)

**共享 FFN、保留有限的私有低秩修正後，學生還能恢復哪些教師計算？** 這是本論文的核心問題。FAD 將結構分配、教師誘導的殘差幾何、輸入可達性與受秩限制的修正，放在同一個受預算限制的計算恢復架構中。

目前 [ICML 格式論文](paper/icml_final2.pdf) 正文8頁、完整35頁；附 [LaTeX來源](paper/ICML2027_FAD_sources.zip)、[投稿程式包](supplementary_code.zip) 與 [純合成理論示意重現包](paper/ICML2027_synthetic_recoverability.zip)。 主要數值設定整理於 Appendix A.1，符號與參數角色索引於 A.7；另見 [參數對照指南](supplementary_code/docs/PARAMETER_GUIDE.md)。

在 K = 19 時，28 層都有私有轉接器，其中 11 層直接接受 FAD 監督。程式索引 16–18 和 19–26 對應公式的第 17–19 和 20–27 層。四種巢狀分組套用相同選層規則後，監督集合會隨預算改變，因此損失曲線不能驗證固定集合的單調性定理。詳見附錄 D.2 和 K.3。

## 一個問題、三個相連的階段

[![作者繪製的Teacher–Student架構及三階段FAD流程](assets/icml2027/figure1.png)](assets/icml2027/figure1.pdf)

1. **結構分配：**以功能替換成本與restricted complete-link grouping，將28個邏輯層分配至19個FFN banks。主設定共用零起算的16–18與19–26層，其餘17層各有自己的bank。
2. **教師幾何：**使用residual-update PCA建立凍結的教師座標，以各層教師尺度與固定、正規化的可靠度權重衡量局部誤差。
3. **計算恢復：**共同最佳化shared banks、每層rank-128私有adapter與FFN scalar，使用decision-token CE及最後有效token的FAD監督。投影rank256與adapter rank128具有不同意義。

結構決定要修復什麼；教師幾何決定如何衡量；學生輸入與私有rank限制可修正的部分。架構圖的紅／藍路徑是示意，並非量測軌跡。FAD不學習連續時間速度場、不解ODE，也不做生成式Flow Matching。

## 主要結果：相近的訓練域分數，仍有不同的跨任務恢復

[![六種恢復目標的平均值、sample SD與跨任務比較](assets/icml2027/objectives.png)](assets/icml2027/objectives.pdf)

在固定Llama-3.2-3B、K=19設定下，六個目標的commonsense平均值只相差 **0.33個百分點**，MMLU five-shot平均值卻相差 **18.01個百分點**。FAD的zero-/five-shot MMLU為 **47.55±3.84%／52.09±1.96%**，相較整體平均最佳替代目標projected isotropic matching，分別提高 **2.53／3.49個百分點**。

誤差棒是三個training seeds的sample SD，不是confidence interval。FAD的commonsense平均值84.84%並非最高；這些結果也不代表統計顯著或所有能力都保留。完整數字與設定見 [結果說明](docs/RESULTS.md)。

## 結構與幾何各自帶來什麼差異？

[![功能替換成本、實際3層與8層共用群組及固定預算分配結果](assets/icml2027/structural.png)](assets/icml2027/structural.pdf)

固定K=19與恢復目標的單次比較中，restricted-late allocation達 **85.30%** commonsense，random為 **82.52%**、adjacent grouping為 **65.74%**。這支持分配方式的重要性，沒有證明目前演算法找到全域最佳配置，也沒有量測定理下界。

[![投影基底與教師precision的單次幾何消融](assets/icml2027/geometry.png)](assets/icml2027/geometry.pdf)

Seed44的消融支持residual-update PCA及layer-conditioned尺度在已測設定中的效果；圖上的 **51.97%／54.10%** 是單次MMLU結果，須與前述三個seed的平均分開。線段只連接同一設定的zero-/five-shot結果。

## 理論說清楚可恢復與不可恢復的部分

固定學生輸入、bank輸出與教師幾何時，條件式最優誤差分成「輸入不可達的誤差」與「rank受限的頻譜尾端」。提高adapter rank只會降低後者；多層共用同一bank還可能受到pairwise比較看不見的聯合限制。

[![純合成的pairwise與joint恢復、潛在維度缺口、可達性及頻譜誤差分解](assets/icml2027/synthetic_recoverability.png)](assets/icml2027/synthetic_recoverability.pdf)

**Figure J.1完全是合成數值示意。** 既有sharp family中，每個pair各有精確可行解，而兩種group的joint最優值為1與6。r=256、adapter rank128下，三／八層群組在共同輸入與共同基底假設下的潛在維度缺口為128與768；這不是實際LLM checkpoint的量測誤差。另一個例子顯示，頻譜誤差歸零後仍留下5的固定可達性誤差。附有CPU程式與獨立精確有理數驗證，不涉及歷史論文實驗。

## 結論的範圍

局部FFN計算恢復、下游任務準確率、完整序列語言模型likelihood是不同結果。任務導向恢復不保證保留完整語言模型能力，實驗觀察到顯著likelihood劣化；C4／WikiText-2、replay與auxiliary-KL完整結果及不利結果保留於Appendix E。Replay是初步的取捨證據。更高壓縮時，FAD在部分設定也失去主要MMLU優勢；儲存參數減少本身不代表推論加速。

[投稿程式包](supplementary_code.zip) 保留原研究程式邏輯、設定與數值，提供53項實作對照、149份原檔案hash核對及可編輯圖表來源。檢查與重現步驟見 [REPRODUCIBILITY.md](REPRODUCIBILITY.md)。

舊static-budget、adaptive-exit與runtime結果仍在 [獨立封存結果頁](docs/ARCHIVED_RESULTS.md) 與 [deployment/](deployment/)；85.66%、主實驗單次85.30%、三seed平均84.84%不可互換。本論文以計算可恢復性為主軸，沒有將部署速度結果當成局部理論的驗證。
