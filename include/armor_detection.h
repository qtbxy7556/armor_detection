#pragma once
#include <opencv2/opencv.hpp>
#include <vector>
#include <iostream>

// 装甲板结构
struct ArmorBox {
    cv::Point2f pts[4];
    ArmorBox() { for(int i=0;i<4;i++) pts[i] = cv::Point2f(0,0); }
};

// PnP位姿结构
struct Pose {
    cv::Mat rvec; // 旋转向量 (3x1)
    cv::Mat tvec; // 平移向量 (3x1)
};

// ---------------- 步骤二函数 ----------------
std::vector<cv::RotatedRect> detectLightBars(const cv::Mat& src,
                                             const cv::Scalar& lower,
                                             const cv::Scalar& upper);

std::vector<cv::Point2f> getLightBarEndpoints(const cv::RotatedRect& rect);

std::vector<ArmorBox> matchLightBars(const std::vector<cv::RotatedRect>& lightBars);

void drawArmorBoxes(cv::Mat& img, const std::vector<ArmorBox>& boxes);

// ---------------- 步骤三函数 ----------------
std::vector<cv::Point3f> armorObjectPoints();

Pose estimatePosePnP(const std::vector<cv::Point2f>& imagePoints,
                     const cv::Mat& cameraMatrix,
                     const cv::Mat& distCoeffs,
                     const std::vector<cv::Point3f>& objectPoints);
