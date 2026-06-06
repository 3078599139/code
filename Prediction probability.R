# ==================== 1. 加载必要的包 ====================
library(randomForest)
library(xgboost)
library(lightgbm)
library(readxl)
library(openxlsx)

# ==================== 2. 加载已保存的模型 ====================
desktop_path <- "C:/Users/田玲玲/Desktop/Model/"
rf_model <- readRDS(paste0(desktop_path, "2-Night_RF_model.rds"))
xgb_model <- readRDS(paste0(desktop_path, "2-Night_XGBoost_model.rds"))
lgb_model <- readRDS(paste0(desktop_path, "2-Night_LightGBM_model.rds"))

# ==================== 3. 加载新数据 ====================
heart <- read_excel(file.choose())

# ==================== 4. 准备特征数据 ====================
# 使用第10-19列作为特征
features <- heart[, 10:17]

# ==================== 5. 模型预测 ====================
# 随机森林预测
rf_pred_prob <- predict(rf_model, features, type = "prob")[, 2]

# XGBoost预测
xgb_matrix <- as.matrix(features)
xgb_pred_prob <- predict(xgb_model, xgb_matrix)

# LightGBM预测
lgb_matrix <- as.matrix(features)
lgb_pred_prob <- predict(lgb_model, lgb_matrix)

# ==================== 6. 集成模型预测 ====================
# 计算三个模型预测概率的平均值
ensemble_pred_prob <- (rf_pred_prob + xgb_pred_prob + lgb_pred_prob) / 3

# ==================== 7. 创建包含前9列和预测概率的结果 ====================
# 提取原始数据的前1-9列
if (ncol(heart) >= 9) {
  result_data <- heart[, 1:9]
} else {
  result_data <- heart[, 1:ncol(heart)]
  cat("警告：数据列数小于9，只保留现有", ncol(heart), "列\n")
}

# 添加集成模型预测概率作为第10列
result_data$YCGL <- ensemble_pred_prob

# ==================== 8. 保存预测结果 ====================
# 保存到Excel
output_path <- "C:/Users/田玲玲/Desktop/Model/"
write.xlsx(result_data, 
           file = file.path(output_path, "Night_集成模型预测概率.xlsx"),
           rowNames = FALSE)

cat("预测完成！结果已保存到：", file.path(output_path, "Night_集成模型预测概率.xlsx"), "\n")
