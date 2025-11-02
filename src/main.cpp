#include "armor_detection.h"
#include <opencv2/opencv.hpp>
#include <iostream>
#include <cmath>

// 计算装甲中心（像素）
cv::Point2f computeCenter2D(const ArmorBox& box) {
    cv::Point2f center(0, 0);
    for (int i = 0; i < 4; ++i) center += box.pts[i];
    return center * 0.25f;
}

// 将 box.pts 排序并返回按 (tl, tr, br, bl) 顺序的点
std::array<cv::Point2f,4> orderBoxPoints(const ArmorBox& box) {
    cv::Point2f c(0,0);
    for (int i=0;i<4;i++) c += box.pts[i];
    c *= 0.25f;

    cv::Point2f tl, tr, br, bl;
    for (int i=0;i<4;i++) {
        cv::Point2f p = box.pts[i];
        if (p.x < c.x && p.y < c.y) tl = p;
        else if (p.x > c.x && p.y < c.y) tr = p;
        else if (p.x > c.x && p.y > c.y) br = p;
        else if (p.x < c.x && p.y > c.y) bl = p;
    }

    auto isValid = [](const cv::Point2f& p){ return !(p.x==0 && p.y==0); };
    if (!isValid(tl) || !isValid(tr) || !isValid(br) || !isValid(bl)) {
        std::vector<cv::Point2f> pts(4);
        for (int i=0;i<4;i++) pts[i] = box.pts[i];
        std::sort(pts.begin(), pts.end(), [](const cv::Point2f &a, const cv::Point2f &b){
            if (std::abs(a.y - b.y) > 1.0f) return a.y < b.y;
            return a.x < b.x;
        });
        if (pts.size() == 4) {
            if (pts[0].x < pts[1].x) { tl = pts[0]; tr = pts[1]; }
            else { tl = pts[1]; tr = pts[0]; }
            if (pts[2].x < pts[3].x) { bl = pts[2]; br = pts[3]; }
            else { bl = pts[3]; br = pts[2]; }
        }
    }

    return {tl, tr, br, bl};
}

int main() {
    std::cout << "[Message]: Armor Detection Running..." << std::endl;

    cv::Mat src = cv::imread("../images/test.png");
    if (src.empty()) {
        std::cerr << "无法读取图片!" << std::endl;
        return -1;
    }

    cv::Scalar lower_red1(0, 100, 100), upper_red1(10, 255, 255);
    cv::Scalar lower_red2(160, 100, 100), upper_red2(180, 255, 255);

    auto lights1 = detectLightBars(src, lower_red1, upper_red1);
    auto lights2 = detectLightBars(src, lower_red2, upper_red2);
    std::vector<cv::RotatedRect> lights = lights1;
    lights.insert(lights.end(), lights2.begin(), lights2.end());

    auto boxes = matchLightBars(lights);
    drawArmorBoxes(src, boxes);

    cv::Mat cameraMatrix = (cv::Mat_<double>(3,3) <<
        9.28130989e+02, 0, 3.77572945e+02,
        0, 9.30138391e+02, 2.83892859e+02,
        0, 0, 1.0
    );
    cv::Mat distCoeffs = (cv::Mat_<double>(1,5) <<
        -2.54433647e-01, 5.69431382e-01,
        3.65405229e-03, -1.09433818e-03, -1.33846840e+00
    );

    const double width_mm = 130.0;
    const double height_mm = 50.0;

    std::vector<cv::Point3f> objectPoints = {
        cv::Point3f(-width_mm/2.0f, -height_mm/2.0f, 0.0f),
        cv::Point3f( width_mm/2.0f, -height_mm/2.0f, 0.0f),
        cv::Point3f( width_mm/2.0f,  height_mm/2.0f, 0.0f),
        cv::Point3f(-width_mm/2.0f,  height_mm/2.0f, 0.0f)
    };

    for (auto &box : boxes) {
        auto ordered = orderBoxPoints(box);
        std::vector<cv::Point2f> imagePoints(4);
        imagePoints[0] = ordered[3]; // bl
        imagePoints[1] = ordered[2]; // br
        imagePoints[2] = ordered[1]; // tr
        imagePoints[3] = ordered[0]; // tl

        cv::Mat rvec, tvec;
        bool ok = cv::solvePnPRansac(objectPoints, imagePoints, cameraMatrix, distCoeffs,
                                     rvec, tvec, false, 100, 8.0, 0.99);
        if (!ok) continue;

        cv::Point2f center_px = computeCenter2D(box);
        cv::circle(src, center_px, 4, cv::Scalar(0,0,255), -1); // 红点

        cv::Point2f tl = ordered[0];
        cv::Point2f tr = ordered[1];
        cv::Point2f br = ordered[2];
        cv::Point2f bl = ordered[3];

        cv::Point2f dirX = tr - tl;
        float normX = cv::norm(dirX);
        if (normX < 1e-6) continue;
        dirX /= normX;

        cv::Point2f dirY = bl - tl;
        float normY = cv::norm(dirY);
        if (normY < 1e-6) continue;
        dirY /= normY;

        float pixelLenX = normX * 3.0f;
        float pixelLenY = normY * 3.0f;

        cv::Point2f endX = center_px + dirX * pixelLenX;
        cv::Point2f endY = center_px + dirY * pixelLenY;

        // 🔹改动：让Z轴稍短（原来是max(width_mm,height_mm)，现在是其一半）
        float z_mm = std::max(width_mm, height_mm) * 0.5f;
        std::vector<cv::Point3f> z3d = { cv::Point3f(0,0,0), cv::Point3f(0,0,z_mm) };
        std::vector<cv::Point2f> z2d;
        cv::projectPoints(z3d, rvec, tvec, cameraMatrix, distCoeffs, z2d);

        cv::Point2f z_delta = z2d[1] - z2d[0];
        cv::Point2f endZ = center_px + z_delta;

        cv::line(src, center_px, endX, cv::Scalar(0,0,255), 3); // X 红
        cv::line(src, center_px, endY, cv::Scalar(0,255,0), 3); // Y 绿
        cv::line(src, center_px, endZ, cv::Scalar(255,0,0), 3); // Z 蓝

        cv::circle(src, endX, 3, cv::Scalar(0,0,255), -1);
        cv::circle(src, endY, 3, cv::Scalar(0,255,0), -1);
        cv::circle(src, endZ, 3, cv::Scalar(255,0,0), -1);
    }

    cv::imshow("Armor Detection - Axes", src);
    cv::waitKey(0);
    return 0;
}
