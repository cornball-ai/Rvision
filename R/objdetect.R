#' @title YuNet Face Detector
#'
#' @description \code{faceDetectorYN} detects faces in an image using the YuNet
#'  deep-learning face detector bundled with OpenCV's \code{dnn}/\code{objdetect}
#'  modules. For each detected face it returns a bounding box, five facial
#'  landmarks (eyes, nose, and mouth corners), and a confidence score.
#'
#' @param image An \code{\link{Image}} object. Color images are interpreted as
#'  BGR; single-channel and 4-channel images are converted automatically.
#'
#' @param model A character string with the path to the YuNet model file (an
#'  ONNX file, e.g. \code{face_detection_yunet_2023mar.onnx}). The model is not
#'  shipped with Rvision; download it from the OpenCV Zoo
#'  (\url{https://github.com/opencv/opencv_zoo}, MIT-licensed).
#'
#' @param config A character string with the path to an optional configuration
#'  file for the model. Leave as \code{""} for ONNX models (default).
#'
#' @param score_threshold A numeric value in [0, 1]. Faces with a confidence
#'  score below this threshold are discarded (default: 0.9).
#'
#' @param nms_threshold A numeric value in [0, 1] controlling non-maximum
#'  suppression of overlapping detections (default: 0.3).
#'
#' @param top_k An integer. Keep at most this many detections before non-maximum
#'  suppression (default: 5000).
#'
#' @return A matrix with one row per detected face and 15 named columns: the
#'  bounding box (\code{x}, \code{y}, \code{width}, \code{height}), the x/y
#'  coordinates of the five landmarks (\code{right_eye}, \code{left_eye},
#'  \code{nose}, \code{right_mouth}, \code{left_mouth}), and the detection
#'  \code{score}. Coordinates follow Rvision's convention (1-indexed, y-up
#'  origin at the bottom-left).
#'
#' @note Coordinates are returned in Rvision's image coordinate system (the
#'  origin is the bottom-left corner and the y-axis points up), consistent with
#'  the rest of the package. \code{x}/\code{y} are the bounding box's upper-left
#'  corner in that system; \code{width}/\code{height} are pixel extents.
#'
#' @author Troy Hernandez, \email{troy.hernandez@@pm.me}
#'
#' @seealso \code{\link{Image}}
#'
#' @examples
#' \dontrun{
#' img <- image(system.file("sample_img/sample.png", package = "Rvision"))
#' faces <- faceDetectorYN(img, "face_detection_yunet_2023mar.onnx")
#' }
#'
#' @export
faceDetectorYN <- function(image, model, config = "", score_threshold = 0.9,
                           nms_threshold = 0.3, top_k = 5000) {
  if (!isImage(image))
    stop("'image' is not an Image object.")

  if (!is.character(model) || length(model) != 1)
    stop("'model' must be a single character string (path to the YuNet model).")

  if (!file.exists(model))
    stop("Model file not found: ", model)

  if (nzchar(config) && !file.exists(config))
    stop("Config file not found: ", config)

  `_faceDetectorYN`(image, model, config, score_threshold, nms_threshold,
                    as.integer(top_k))
}
