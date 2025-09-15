#include <opencv2/opencv.hpp>
#include <Eigen/Dense>
#include <cmath>
#include <vector>
#include <iostream>
#include <limits>
#include <cstdint>
#include <algorithm>
#include <iomanip>
#include <complex>
#include <filesystem>
#include <fstream>

using namespace cv;
using namespace Eigen;
using namespace std;
using namespace std::complex_literals;

#define M_PI 3.1415926535
// -------------------------- 1. 相机参数结构体 --------------------------
struct CameraParams {
    Point2d DistortionCenter;       // 畸变中心 (cx, cy)，1-based
    vector<double> MappingCoefficients; // 映射系数 [k0, k1, k2, k3]
    Matx22d StretchMatrix;          // 拉伸矩阵
};

// -------------------------- 2. 工具函数 --------------------------
// 角度转弧度
inline double deg2rad(double deg) {
    return deg * M_PI / 180.0;
}

// 多项式求值（系数为高次到低次：coeff[0]*x^n + coeff[1]*x^(n-1) + ... + coeff[n]）
double polyval(const vector<double>& coeff, double x) {
    int n = coeff.size();
    if (n == 0) return 0.0;
    double result = coeff[0];
    for (int i = 1; i < n; ++i) {
        result = result * x + coeff[i];
    }
    return result;
}

// 三次方程求根（辅助四次方程求解）
vector<complex<double>> solveCubic(double a, double b, double c, double d) {
    // 三次方程：a*x? + b*x? + c*x + d = 0（a≠0）
    if (fabs(a) < 1e-12) {
        return {}; // 不是三次方程
    }
    double p = b / a;
    double q = c / a;
    double r = d / a;

    double delta0 = q * q - 3 * p * r;
    double delta1 = 2 * q * q * q - 9 * p * q * r + 27 * p * p * p * r - 27 * r * r; // 修正三次方程判别式
    complex<double> C = pow((delta1 + sqrt(complex<double>(delta1 * delta1 - 4 * delta0 * delta0 * delta0))) / 2.0, 1.0 / 3.0);
    complex<double> x1 = -1.0 / 3.0 * p + (C + delta0 / C);

    // 另外两个根（利用复平面单位根）
    complex<double> omega = -0.5 + 0.86602540378i; // 120度单位根
    complex<double> omega2 = -0.5 - 0.86602540378i; // 240度单位根
    complex<double> x2 = -1.0 / 3.0 * p + (omega * C + delta0 / (omega * C));
    complex<double> x3 = -1.0 / 3.0 * p + (omega2 * C + delta0 / (omega2 * C));

    return { x1, x2, x3 };
}

// 修正四次方程求解中的复数运算错误
vector<complex<double>> solveQuartic(const vector<double>& coeff) {
    // 四次方程：a*x? + b*x? + c*x? + d*x + e = 0（coeff = [a,b,c,d,e]）
    if (coeff.size() != 5 || fabs(coeff[0]) < 1e-12) {
        return {}; // 不是四次方程
    }
    double a = coeff[0], b = coeff[1], c = coeff[2], d = coeff[3], e = coeff[4];

    // 化为首项系数为1的方程：x? + p*x? + q*x? + r*x + s = 0
    double p = b / a;
    double q = c / a;
    double r = d / a;
    double s = e / a;

    // 构造辅助三次方程：y? - q*y? + (p*r - 4*s)*y + (4*q*s - p*p*s - r*r) = 0
    double a3 = 1.0;
    double b3 = -q;
    double c3 = p * r - 4 * s;
    double d3 = 4 * q * s - p * p * s - r * r;
    vector<complex<double>> yRoots = solveCubic(a3, b3, c3, d3);

    // 选择一个实根y（优先取最简单的实根）
    complex<double> y;
    bool foundReal = false;
    for (const auto& yr : yRoots) {
        if (fabs(yr.imag()) < 1e-8) { // 虚部可忽略，视为实根
            y = yr;
            foundReal = true;
            break;
        }
    }
    if (!foundReal) {
        y = yRoots[0]; // 若无实根，取第一个复根
    }

    // 计算sqrt项 - 修正：将所有常量转换为complex<double>避免类型不匹配
    complex<double> sqrt1 = sqrt(complex<double>(0.5) * p * p + y - q);
    complex<double> sqrt2;

    // 修正除法和乘法中的类型转换
    if (fabs(sqrt1.real()) < 1e-8 && fabs(sqrt1.imag()) < 1e-8) {
        sqrt2 = sqrt(complex<double>(0.5) * p * p + complex<double>(2.0) * y - q
            - (p * p * p - complex<double>(4.0) * p * q + complex<double>(8.0) * r)
            / (complex<double>(4.0) * sqrt1));
    }
    else {
        sqrt2 = sqrt(complex<double>(0.5) * p * p + complex<double>(2.0) * y - q
            - (p * p * p - complex<double>(4.0) * p * q + complex<double>(8.0) * r)
            / (complex<double>(4.0) * sqrt1));
    }

    // 求解四个根
    vector<complex<double>> roots(4);
    roots[0] = -complex<double>(0.25) * p + complex<double>(0.5) * sqrt1 + complex<double>(0.5) * sqrt2;
    roots[1] = -complex<double>(0.25) * p + complex<double>(0.5) * sqrt1 - complex<double>(0.5) * sqrt2;
    roots[2] = -complex<double>(0.25) * p - complex<double>(0.5) * sqrt1 + complex<double>(0.5) * sqrt2;
    roots[3] = -complex<double>(0.25) * p - complex<double>(0.5) * sqrt1 - complex<double>(0.5) * sqrt2;

    return roots;
}

vector<complex<double>> polyRoots(const vector<double>& coeffs) {
    int n = coeffs.size() - 1; // 多项式次数
    if (n <= 0) return {};

    // 构造 companion matrix
    MatrixXd companion = MatrixXd::Zero(n, n);
    companion.block(1, 0, n - 1, n - 1) = MatrixXd::Identity(n - 1, n - 1);

    for (int i = 0; i < n; i++) {
        companion(0, i) = -coeffs[i + 1] / coeffs[0];
    }

    // 求特征值
    EigenSolver<MatrixXd> solver(companion);
    VectorXcd roots = solver.eigenvalues();

    // 转存到 vector
    vector<complex<double>> result(n);
    for (int i = 0; i < n; i++) {
        result[i] = roots[i];
    }
    return result;
}


// -------------------------- 3. 计算入射角theta --------------------------
vector<double> computeTheta(const vector<Point3d>& worldPoints) {
    int N = worldPoints.size();
    vector<double> theta(N);
    for (int i = 0; i < N; ++i) {
        double x = worldPoints[i].x;
        double y = worldPoints[i].y;
        double z = worldPoints[i].z;

        double norm = sqrt(x * x + y * y + z * z);
        if (norm < DBL_EPSILON) norm = DBL_EPSILON;

        double z_norm = z / norm;
        theta[i] = acos(z_norm);
    }
    return theta;
}

// -------------------------- 4. 求解逆多项式（不依赖Eigen/Polynomial） --------------------------
vector<double> findPolyInv(const CameraParams& params, int nbSample = 100, double sampleRatio = 0.9, int maxDegree = 25) {
    if (params.MappingCoefficients.size() != 4) {
        cerr << "[Error] MappingCoefficients must have 4 elements!" << endl;
        exit(EXIT_FAILURE);
    }
    if (sampleRatio < 0.0 || sampleRatio > 1.0) {
        cerr << "[Error] sampleRatio must be between 0 and 1!" << endl;
        exit(EXIT_FAILURE);
    }

    cout << "[Info] Start approximating inverse function..." << endl;

    // 生成theta采样点
    vector<double> theta(nbSample);
    double thetaStart = 0.0;
    double thetaEnd = M_PI * sampleRatio;
    double thetaStep = (thetaEnd - thetaStart) / (nbSample - 1);
    for (int i = 0; i < nbSample; ++i) {
        theta[i] = thetaStart + i * thetaStep;
    }

    // 鱼眼模型泰勒系数 [k0, 0, k1, k2, k3]
    vector<double> taylorCoeff = {
        params.MappingCoefficients[0], 0.0,
        params.MappingCoefficients[1], params.MappingCoefficients[2],
        params.MappingCoefficients[3]
    };

    // 计算每个theta对应的rho（正实根最小值）
    vector<double> rho(nbSample);
    for (int i = 0; i < nbSample; ++i) {
        // 反转泰勒系数（对应MATLAB flip）
        vector<double> taylorTmp = taylorCoeff;
        reverse(taylorTmp.begin(), taylorTmp.end()); // [k3, k2, k1, 0, k0]

        // 调整系数：taylorTmp(end-1) -= tan(pi/2 - theta(i))
        double tanVal = tan(M_PI / 2 - theta[i]);
        taylorTmp[3] -= tanVal; // 0-based index 3（对应MATLAB end-1）

        // 用费拉里法求解四次方程根（taylorTmp为[a,b,c,d,e]，对应a*x? + b*x? + c*x? + d*x + e = 0）
        //vector<complex<double>> roots = solveQuartic(taylorTmp);
        vector<complex<double>> roots = polyRoots(taylorTmp);
        // 筛选正实根（虚部趋近于0，实部>0）
        vector<double> realRoots;
        for (const auto& root : roots) {
            if (fabs(root.imag()) < 1e-8) { // 视为实根
                double realPart = root.real();
                if (realPart > 0.0) {
                    realRoots.push_back(realPart);
                }
            }
        }

        // 确定rho值
        if (realRoots.empty()) {
            rho[i] = (i > 0) ? rho[i - 1] : 0.0; // 用邻近值填充
        }
        else {
            rho[i] = *min_element(realRoots.begin(), realRoots.end());
        }
    }

    // 多项式拟合（最小二乘）
    double maxError = numeric_limits<double>::infinity();
    int deg = 1;
    vector<double> invCoeff;

    while (maxError > 0.01 && deg < maxDegree) {
        int N = theta.size();
        MatrixXd A(N, deg + 1);
        VectorXd b(N);

        for (int i = 0; i < N; ++i) {
            double t = theta[i];
            for (int j = 0; j <= deg; ++j) {
                A(i, j) = pow(t, deg - j); // 高次到低次
            }
            b(i) = rho[i];
        }

        VectorXd x = A.colPivHouseholderQr().solve(b);
        maxError = 0.0;
        for (int i = 0; i < N; ++i) {
            double fitVal = polyval(vector<double>(x.data(), x.data() + x.size()), theta[i]);
            maxError = max(maxError, fabs(rho[i] - fitVal));
        }

        invCoeff.assign(x.data(), x.data() + x.size());
        deg++;
    }

    cout << "[Info] Polynomial fitting completed. Error: " << fixed << setprecision(4) << maxError << endl;
    cout << "[Info] Polynomial Degree: " << (deg - 1) << endl;
    return invCoeff;
}

// -------------------------- 5. 主去畸变函数 --------------------------
Mat undistorimgRen(const Mat& dimg, const CameraParams& instriction) {
    Mat dimgDouble;
    dimg.convertTo(dimgDouble, CV_64F);

    int h = dimgDouble.rows;
    int w = dimgDouble.cols;
    int nCh = dimgDouble.channels();
    double fov = 170.0;

    // 生成透视图像网格点（1-based）
    vector<Point2d> uvPointsUndistort;
    for (int v = 1; v <= h; ++v) {
        for (int u = 1; u <= w; ++u) {
            uvPointsUndistort.emplace_back(u, v);
        }
    }
    int nbPoints = uvPointsUndistort.size();

    // 计算焦距f
    double f = max(h, w) / (2 * tan(deg2rad(fov / 2)));

    // 构造3D世界点
    vector<Point3d> worldPoints;
    for (const auto& uv : uvPointsUndistort) {
        double X = uv.x - w / 2.0;
        double Y = uv.y - h / 2.0;
        double Z = f;
        worldPoints.emplace_back(X, Y, Z);
    }

    // 求解逆多项式系数
    vector<double> invCoeff = findPolyInv(instriction, 100, 0.9, 25);

    // 计算入射角theta和rho
    vector<double> theta = computeTheta(worldPoints);
    vector<double> rho(nbPoints);
    for (int i = 0; i < nbPoints; ++i) {
        rho[i] = polyval(invCoeff, theta[i]);
    }

    // 计算透视半径（避免除零）
    vector<double> perspectiveRadius(nbPoints);
    for (int i = 0; i < nbPoints; ++i) {
        double X = worldPoints[i].x;
        double Y = worldPoints[i].y;
        perspectiveRadius[i] = sqrt(X * X + Y * Y);
        if (perspectiveRadius[i] < DBL_EPSILON) {
            perspectiveRadius[i] = DBL_EPSILON;
        }
    }

    // 计算鱼眼图像坐标
    vector<Point2d> uvFisheyePoints(nbPoints);
    double cx = instriction.DistortionCenter.x;
    double cy = instriction.DistortionCenter.y;
    for (int i = 0; i < nbPoints; ++i) {
        double X = worldPoints[i].x;
        double Y = worldPoints[i].y;
        double r = perspectiveRadius[i];
        double rx = rho[i] / r;

        double fx = rx * X + cx;
        double fy = rx * Y + cy;
        uvFisheyePoints[i] = Point2d(fx, fy);
    }

    // 筛选有效像素
    vector<Point2d> validPerspUV, validFisheyeUV;
    for (int i = 0; i < nbPoints; ++i) {
        double u = uvFisheyePoints[i].x;
        double v = uvFisheyePoints[i].y;
        if (u >= 0.0 - 1e-8 && u <= w + 1e-8 &&
            v >= 0.0 - 1e-8 && v <= h + 1e-8) {
            validPerspUV.push_back(uvPointsUndistort[i]);
            validFisheyeUV.push_back(uvFisheyePoints[i]);
        }
    }
    int numValid = validPerspUV.size();
    if (numValid == 0) {
        cerr << "[Warning] No valid pixels found!" << endl;
        return Mat::zeros(h, w, CV_64FC(nCh));
    }

    // 鱼眼坐标四舍五入
    vector<uint32_t> validFisheyeU(numValid), validFisheyeV(numValid);
    for (int i = 0; i < numValid; ++i) {
        validFisheyeU[i] = static_cast<uint32_t>(round(validFisheyeUV[i].x));
        validFisheyeV[i] = static_cast<uint32_t>(round(validFisheyeUV[i].y));
        validFisheyeU[i] = max(1U, min(static_cast<uint32_t>(w), validFisheyeU[i]));
        validFisheyeV[i] = max(1U, min(static_cast<uint32_t>(h), validFisheyeV[i]));
    }

    // 赋值到透视图像
    Mat perspectiveIm = Mat::zeros(h, w, CV_64FC(nCh));
    for (int ch = 0; ch < nCh; ++ch) {
        for (int i = 0; i < numValid; ++i) {
            uint32_t u_p = static_cast<uint32_t>(validPerspUV[i].x) - 1;
            uint32_t v_p = static_cast<uint32_t>(validPerspUV[i].y) - 1;
            uint32_t u_f = validFisheyeU[i] - 1;
            uint32_t v_f = validFisheyeV[i] - 1;

            // 取到行指针，再加 ch 偏移
            perspectiveIm.ptr<double>(v_p, u_p)[ch] = dimgDouble.ptr<double>(v_f, u_f)[ch];
        }
    }


    perspectiveIm /= 255.0;
    return perspectiveIm;
}

// -------------------------- 6. 主函数 --------------------------
int main() {
    std::string path = R"(C:\Users\31422\Desktop\122mm\pic2_in_2.png)";
    string imagePath = "D://crepos//img_restort_matlab//data//img_cal//122mm//3.png";

    // 检查文件是否存在
    ifstream file(imagePath);
    if (!file.is_open()) {
        cout << "错误：文件不存在或无法访问！" << endl;
        cout << "请检查以下路径是否正确：" << endl;
        cout << imagePath << endl;
        return -1;
    }
    file.close();
    cv::Mat fisheyeImg = cv::imread(imagePath, cv::IMREAD_GRAYSCALE);

    if (fisheyeImg.empty()) {
        cerr << "[Error] Failed to read fisheye image!" << endl;
        return EXIT_FAILURE;
    }

    CameraParams camParams;
    camParams.DistortionCenter = Point2d(391.2754, 174.3325);
    camParams.MappingCoefficients = { 273.779, 1.6479e-04, -1.7334e-06, -5.6691e-10 };
    camParams.StretchMatrix = Matx22d(1.0, 0.0, 0.0, 1.0);

    Mat perspectiveImg = undistorimgRen(fisheyeImg, camParams);
    Mat resultImg;
    perspectiveImg.convertTo(resultImg, CV_8UC3, 255.0);

    imshow("Fisheye Input", fisheyeImg);
    imshow("Perspective Output", resultImg);
    imwrite("perspective_output.jpg", resultImg);

    waitKey(0);
    return EXIT_SUCCESS;
}
