#include "armor_detection.h"

// ---------------- 步骤二实现 ----------------
std::vector<cv::RotatedRect> detectLightBars(const cv::Mat& src,
                                             const cv::Scalar& lower,
                                             const cv::Scalar& upper) {
    cv::Mat hsv, mask;
    cv::cvtColor(src, hsv, cv::COLOR_BGR2HSV);
    cv::inRange(hsv, lower, upper, mask);

    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3,3));
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    std::vector<cv::RotatedRect> lightBars;
    for(auto& cnt : contours) {
        cv::RotatedRect rect = cv::minAreaRect(cnt);
        float w = rect.size.width;
        float h = rect.size.height;
        float ratio = std::max(w,h) / std::min(w,h);
        if(ratio > 2.0 && std::min(w,h) > 5) {
            lightBars.push_back(rect);
        }
    }
    return lightBars;
}

std::vector<cv::Point2f> getLightBarEndpoints(const cv::RotatedRect& rect) {
    cv::Point2f vertices[4];
    rect.points(vertices);

    float d01 = cv::norm(vertices[0]-vertices[1]);
    float d12 = cv::norm(vertices[1]-vertices[2]);

    if(d01 > d12)
        return {vertices[0], vertices[1]};
    else
        return {vertices[1], vertices[2]};
}

std::vector<ArmorBox> matchLightBars(const std::vector<cv::RotatedRect>& lightBars) {
    std::vector<ArmorBox> boxes;
    for(size_t i=0;i<lightBars.size();++i){
        for(size_t j=i+1;j<lightBars.size();++j){
            auto l1 = lightBars[i];
            auto l2 = lightBars[j];

            if(std::abs(l1.size.height - l2.size.height) < 10) {
                float angle_diff = std::abs(l1.angle - l2.angle);
                if(angle_diff < 10.0){
                    ArmorBox box;
                    auto e1 = getLightBarEndpoints(l1);
                    auto e2 = getLightBarEndpoints(l2);

                    box.pts[0] = e1[0];
                    box.pts[1] = e1[1];
                    box.pts[2] = e2[1];
                    box.pts[3] = e2[0];

                    boxes.push_back(box);
                }
            }
        }
    }
    return boxes;
}

void drawArmorBoxes(cv::Mat& img, const std::vector<ArmorBox>& boxes) {
    for(auto& box : boxes){
        for(int i=0;i<4;i++){
            cv::line(img, box.pts[i], box.pts[(i+1)%4], cv::Scalar(0,255,0), 2);
        }
    }
}

// ---------------- 步骤三实现 ----------------
std::vector<cv::Point3f> armorObjectPoints() {
    // 原点在四个点中心，装甲板宽 20 mm，高 40 mm
    float half_w = 10.f;
    float half_h = 20.f;
    return {
        {-half_w,  half_h, 0.f}, // 左上
        { half_w,  half_h, 0.f}, // 右上
        { half_w, -half_h, 0.f}, // 右下
        {-half_w, -half_h, 0.f}  // 左下
    };
}

Pose estimatePosePnP(const std::vector<cv::Point2f>& imagePoints,
                     const cv::Mat& cameraMatrix,
                     const cv::Mat& distCoeffs,
                     const std::vector<cv::Point3f>& objectPoints)
{
    Pose pose;
    if(imagePoints.size() != objectPoints.size() || imagePoints.size() < 4) {
        std::cerr << "图像点和三维点数量不匹配！" << std::endl;
        return pose;
    }

    cv::solvePnPRansac(objectPoints, imagePoints, cameraMatrix, distCoeffs,
                       pose.rvec, pose.tvec,
                       false, 100, 8.0, 0.99);
    return pose;
}
