# ==================== 前期准备：加载依赖包 ====================
# 安装缺失包（若需要）
# install.packages("ggplot2")
# 加载包
library(ggplot2)
library(gridExtra)
library(dplyr)
library(tidyr)
library(viridis)
library(fastshap)
library(xgboost)
library(lightgbm)
library(readxl)
library(ggbeeswarm)
library(randomForest)
library(patchwork)

# ==================== 1. 加载已保存的模型 ====================
cat("加载已保存的模型...\n")

desktop_path <- "C:/Users/田玲玲/Desktop/Model/"

# 加载三个基础模型
rf_model <- readRDS(paste0(desktop_path, "2-Night_RF_model.rds"))
xgb_model <- readRDS(paste0(desktop_path, "2-Night_XGBoost_model.rds"))
lgb_model <- readRDS(paste0(desktop_path, "2-Night_LightGBM_model.rds"))

cat("模型加载完成！\n")

# ==================== 2. 准备测试集数据 ====================
# 加载测试集
cat("请选择测试集Excel文件...\n")
test <- read_excel(file.choose())
test_data <- test[, 10:17]  # 自变量（10-17列）

# 获取特征名称
feature_names <- colnames(test_data)
cat("测试集特征：", paste(feature_names, collapse = ", "), "\n")

# ==================== 3. 计算SHAP值 ====================
cat("\n计算各模型SHAP值...\n")

# 随机森林预测函数
predict_rf <- function(object, newdata) {
  predict(object, newdata, type = "prob")[, 2]
}

# 计算随机森林SHAP值
set.seed(123)
shap_values_rf <- fastshap::explain(
  rf_model,
  X = test_data,
  pred_wrapper = predict_rf,
  nsim = 100
)

# 计算XGBoost SHAP值
xgb_test_matrix <- as.matrix(test_data)
shap_values_xgb <- predict(xgb_model, xgb_test_matrix, predcontrib = TRUE)
shap_contrib_xgb <- shap_values_xgb[, -ncol(shap_values_xgb), drop = FALSE]
colnames(shap_contrib_xgb) <- feature_names

# LightGBM预测函数
predict_lgb <- function(object, newdata) {
  predict(object, as.matrix(newdata))
}

# 计算LightGBM SHAP值
shap_values_lgb <- fastshap::explain(
  lgb_model,
  X = test_data,
  pred_wrapper = predict_lgb,
  nsim = 100
)

# ==================== 4. 计算集成模型的SHAP值（加权平均） ====================
cat("计算集成模型的SHAP值（加权平均）...\n")

# 确保所有矩阵维度一致
if (all(dim(shap_values_rf) == dim(shap_contrib_xgb)) &&
    all(dim(shap_contrib_xgb) == dim(shap_values_lgb))) {
  
  # 计算加权平均SHAP值（等权重）
  shap_ensemble <- (shap_values_rf + shap_contrib_xgb + shap_values_lgb) / 3
  
  cat("集成模型SHAP值计算完成！\n")
  cat("SHAP值矩阵维度：", dim(shap_ensemble), "\n")
} else {
  cat("警告：不同模型的SHAP值矩阵维度不一致，自动对齐矩阵...\n")
  
  # 强制对齐矩阵维度（确保特征顺序一致）
  shap_rf_mat <- as.matrix(shap_values_rf)[, feature_names, drop = FALSE]
  shap_xgb_mat <- as.matrix(shap_contrib_xgb)[, feature_names, drop = FALSE]
  shap_lgb_mat <- as.matrix(shap_values_lgb)[, feature_names, drop = FALSE]
  
  # 加权平均
  shap_ensemble <- (shap_rf_mat + shap_xgb_mat + shap_lgb_mat) / 3
  
  cat("对齐后集成SHAP值矩阵维度：", dim(shap_ensemble), "\n")
}

# ==================== 5. 整理SHAP数据用于绘图（条形图和蜂巢图） ====================
cat("整理SHAP数据用于绘图...\n")

# 计算特征重要性
shap_importance <- as.data.frame(shap_ensemble) %>%
  summarise_all(~mean(abs(.))) %>%
  pivot_longer(cols = everything(), names_to = "Feature", values_to = "Mean_Abs_SHAP") %>%
  arrange(desc(Mean_Abs_SHAP))

# 创建SHAP长格式数据
shap_long <- as.data.frame(shap_ensemble) %>%
  mutate(Sample_ID = 1:nrow(.)) %>%
  pivot_longer(cols = -Sample_ID, names_to = "Feature", values_to = "SHAP_Value")

# 创建特征值长格式数据
feature_values_long <- test_data %>%
  mutate(Sample_ID = 1:nrow(.)) %>%
  pivot_longer(cols = -Sample_ID, names_to = "Feature", values_to = "Feature_Value")

# 合并数据
shap_swarm_data <- left_join(
  shap_long,
  feature_values_long,
  by = c("Sample_ID", "Feature")
) %>%
  # 按特征重要性排序
  mutate(Feature = factor(Feature, levels = rev(shap_importance$Feature)))

# 同样对重要性数据排序
shap_importance <- shap_importance %>%
  mutate(Feature = factor(Feature, levels = rev(shap_importance$Feature)))

# ==================== 6. 创建特征重要性条形图 ====================
cat("创建特征重要性条形图...\n")

bar_plot <- ggplot(shap_importance, aes(x = Mean_Abs_SHAP, y = Feature)) +
  geom_bar(stat = "identity", fill = "gray70", alpha = 0.8, width = 0.7) +
  geom_text(aes(label = round(Mean_Abs_SHAP, 4)), 
            hjust = -0.1, size = 3.5, color = "black") +
  scale_x_continuous(
    name = "Mean(|SHAP value|)",
    expand = expansion(mult = c(0, 0.15)),
    breaks = seq(0, max(shap_importance$Mean_Abs_SHAP) * 1.15, by = 0.2)
  ) +
  labs(title = "SHAP Feature Importance_Night", y = NULL) +
  theme_bw() +
  theme(
    plot.title = element_text(hjust = 0.5, size = 12, face = "bold"),
    axis.title.x = element_text(size = 11, face = "italic"),
    axis.text.y = element_text(size = 10),
    axis.text.x = element_text(size = 9),
    legend.position = "none",
    panel.grid.major.y = element_blank(),
    panel.grid.minor.y = element_blank(),
    panel.grid.major.x = element_line(color = "gray90", linetype = "dashed"),
    panel.grid.minor.x = element_blank(),
    plot.margin = ggplot2::margin(t = 10, r = 10, b = 5, l = 10),
    panel.border = element_rect(color = "black", size = 1)
  )

# ==================== 7. 创建SHAP蜂巢图 ====================
shap_range <- range(shap_swarm_data$SHAP_Value, na.rm = TRUE)
shap_breaks <- pretty(shap_range, n = 5)

# 对特征值进行标准化
shap_swarm_data <- shap_swarm_data %>%
  group_by(Feature) %>%
  mutate(
    Feature_Value_norm = (Feature_Value - min(Feature_Value, na.rm = TRUE)) / 
      (max(Feature_Value, na.rm = TRUE) - min(Feature_Value, na.rm = TRUE))
  ) %>%
  ungroup()

# 使用顶级期刊常用的蓝-红渐变（Diverging RdBu色系）
swarm_plot <- ggplot(shap_swarm_data, aes(x = SHAP_Value, y = Feature, color = Feature_Value_norm)) +
  
  # 使用geom_jitter
  geom_jitter(
    shape = 16, 
    size = 1,   #控制点的大小。
    alpha = 0.7,    #控制点的透明度。
    width = 0,  # x轴方向的抖动
    height = 0.15   # y轴方向的抖动
  ) +
  
  # 选项2: 使用viridis的plasma色系（现代期刊常用）
  scale_color_viridis_c(
    option = "plasma",
    name = "Feature Value",
    breaks = c(0, 1),
    labels = c("Low", "High"),
    guide = guide_colorbar(
      title.position = "top",
      title.hjust = 0.5,
      barwidth = unit(4, "cm"),
      barheight = unit(0.3, "cm")
    )) +
  
  scale_x_continuous(
    name = "SHAP value (impact on model output)",
    limits = c(min(shap_breaks), max(shap_breaks)),
    breaks = shap_breaks
  ) +
  
  geom_vline(xintercept = 0, linetype = "dashed", color = "black", size = 0.8, alpha = 0.8) +
  
  theme_bw() +
  theme(
    axis.title.x = element_text(size = 11, face = "italic"),
    axis.title.y = element_blank(),
    axis.text.y = element_text(size = 10),
    axis.text.x = element_text(size = 9),
    legend.title = element_text(size = 10),
    legend.text = element_text(size = 8),
    legend.position = "bottom",
    panel.grid.major.y = element_blank(),
    panel.grid.minor.y = element_blank(),
    panel.grid.major.x = element_line(color = "gray90", linetype = "dashed"),
    panel.grid.minor.x = element_blank(),
    plot.margin = ggplot2::margin(t = 5, r = 10, b = 10, l = 10),
    panel.border = element_rect(color = "black", size = 1)
  )

# ==================== 8. 组合图表（重要性条形图 + 蜂巢图） ====================
cat("组合重要性条形图和蜂巢图...\n")

final_summary_plot <- gridExtra::grid.arrange(
  bar_plot,
  swarm_plot,
  ncol = 1,
  heights = c(0.4, 0.6)
)

# ==================== 8. 组合图表（重要性条形图 + 蜂巢图） ====================
cat("组合重要性条形图和蜂巢图...\n")

# 使用patchwork组合图形
final_summary_plot <- bar_plot / swarm_plot + 
  plot_layout(heights = c(0.4, 0.6))

# 保存图形到文件
ggsave(
  filename = paste0(desktop_path, "SHAP_summary_plot_Night.pdf"),
  plot = final_summary_plot,
  width = 8,
  height = 8,
  dpi = 300
)

# ==================== 9. 绘制单个变量的SHAP依赖图 ====================
cat("\n绘制并显示每个变量的SHAP依赖图...\n")

# 自定义主题：白色背景，加边框，无图例
shap_theme <- theme_minimal(base_size = 12) +
  theme(
    plot.title = element_text(hjust = 0.5, face = "bold", size = 14),
    axis.title = element_text(size = 12),
    axis.text = element_text(size = 10),
    panel.border = element_rect(color = "black", fill = NA, size = 0.8), # 添加边框
    panel.grid.minor = element_blank(),
    plot.background = element_rect(fill = "white", color = NA), # 白色背景
    panel.background = element_rect(fill = "white", color = NA), # 白色背景
    legend.position = "none"
  )

# 为每个特征绘制SHAP依赖图并显示
for (i in 1:ncol(test_data)) {
  feature_name <- feature_names[i]
  
  # 准备绘图数据
  plot_data <- data.frame(
    Feature_Value = test_data[[feature_name]],
    SHAP_Value = shap_ensemble[, i]
  )
  
  # 创建SHAP依赖图
  p <- ggplot(plot_data, aes(x = Feature_Value, y = SHAP_Value)) +
    geom_point(alpha = 0.6, size = 1.5, color = "#3366cc") + # 蓝色点
    geom_smooth(method = "loess", se = FALSE, color = "#cc3366", size = 1) + # 趋势线，无阴影
    labs(
        title = paste("Night_SHAP依赖图:", feature_name),
      x = paste(feature_name, "值"),
      y = "SHAP值（对预测的贡献）"
    ) +
    geom_hline(yintercept = 0, linetype = "dashed", color = "gray50") +
    shap_theme
  
  # 显示图形
  print(p)
  
  # 等待用户确认继续显示下一个图
  if (i < ncol(test_data)) {
    cat("已显示:", feature_name, "的SHAP依赖图。按回车键继续下一个...\n")
    readline()
  } else {
    cat("已显示最后一个特征:", feature_name, "的SHAP依赖图。\n")
  }
}
cat("\n所有SHAP依赖图已显示完成！\n")
