// Text shown for a hand: the letter and the corrections from feedback/feedback.py.

import { getErrors } from "./api.js";

// Messages for captures where the classifier did not accept a letter.
// In these cases no corrective feedback is requested.
export const STATUS_MESSAGES = {
  no_hand: "No hand found. Show your hand to the camera.",
  landmarks_unavailable: "Could not read your fingers. Move your hand closer to the camera.",
  multiple_hands: "Two hands found. Show only one hand.",
  uncertain_letter: "Could not tell which letter this is. Try again.",
};

// Lines for a frame or photo without an accepted letter.
export function statusLines(annotation) {
  const lines = [STATUS_MESSAGES[annotation.status] ?? "Show your hand to the camera"];
  if (annotation.status === "uncertain_letter" && annotation.candidate_letter) {
    const guess = Math.round(annotation.classification_score * 100);
    lines.push(`Best guess: ${annotation.candidate_letter} (${guess}%, not sure enough)`);
  }
  return lines;
}

// Lines for a saved photo: its letter, then what to correct.
// Photos saved before the classifier was added have no "status".
export async function photoLines(name, annotation) {
  if (!annotation) return [];
  if (annotation.status !== "ok") return annotation.status ? statusLines(annotation) : [];
  const score = Math.round(annotation.classification_score * 100);
  const letterLine = `Letter: ${annotation.predicted_letter} (${score}% recognition confidence)`;
  try {
    // Also saved as backend/data/raw/<name>_errors.json
    const { errors, feedback } = await getErrors(name);
    console.debug("Signage errors", name, errors);
    return [letterLine, ...(feedback?.lines ?? [])];
  } catch (err) {
    console.error(err);
    return [letterLine, "Could not check your finger positions. Try taking another photo."];
  }
}
