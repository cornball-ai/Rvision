// Bindings for OpenCV's objdetect module.
//
// Coordinate convention: OpenCV uses a top-left, 0-indexed pixel origin; Rvision
// reports coordinates 1-indexed with a bottom-left (y-up) origin, matching the
// rest of the package (see e.g. _houghCircles in feature.h). Every (x, y) point
// returned here is therefore mapped x -> x + 1 and y -> nrow - y.

Rcpp::NumericMatrix _faceDetectorYN(Image& image, std::string model, std::string config,
                                    double scoreThreshold, double nmsThreshold, int topK)
{
  cv::Mat input;

  if (image.GPU)
  {
    image.uimage.copyTo(input);
  }
  else
  {
    input = image.image;
  }

  // YuNet expects an 8-bit, 3-channel BGR image.
  if (input.depth() != CV_8U)
  {
    input.convertTo(input, CV_8U);
  }

  if (input.channels() == 1)
  {
    cv::cvtColor(input, input, cv::COLOR_GRAY2BGR);
  }
  else if (input.channels() == 4)
  {
    cv::cvtColor(input, input, cv::COLOR_BGRA2BGR);
  }

  cv::Ptr<cv::FaceDetectorYN> detector = cv::FaceDetectorYN::create(
    model, config, cv::Size(input.cols, input.rows),
    (float)scoreThreshold, (float)nmsThreshold, topK);

  cv::Mat faces;
  detector->detect(input, faces);

  int n = faces.empty() ? 0 : faces.rows;
  Rcpp::NumericMatrix out(n, 15);
  colnames(out) = Rcpp::CharacterVector::create(
    "x", "y", "width", "height",
    "right_eye_x", "right_eye_y", "left_eye_x", "left_eye_y",
    "nose_x", "nose_y", "right_mouth_x", "right_mouth_y",
    "left_mouth_x", "left_mouth_y", "score");

  double nr = image.nrow();

  for (int i = 0; i < n; i++)
  {
    // Bounding box: OpenCV gives the top-left corner (x, y) plus width/height.
    out(i, 0) = faces.at<float>(i, 0) + 1;   // x  (1-indexed)
    out(i, 1) = nr - faces.at<float>(i, 1);  // y  (flipped to y-up)
    out(i, 2) = faces.at<float>(i, 2);       // width  (extent, unflipped)
    out(i, 3) = faces.at<float>(i, 3);       // height (extent, unflipped)

    // Five landmarks: right eye, left eye, nose tip, right mouth, left mouth.
    for (int k = 0; k < 5; k++)
    {
      out(i, 4 + 2 * k)     = faces.at<float>(i, 4 + 2 * k) + 1;
      out(i, 4 + 2 * k + 1) = nr - faces.at<float>(i, 4 + 2 * k + 1);
    }

    out(i, 14) = faces.at<float>(i, 14);     // score
  }

  return out;
}
