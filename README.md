# PalmOne — local palm biometric payment prototype

A local educational prototype with:
- React-free, lightweight web UI served by Flask
- Dataset registration from JPG/PNG images
- Browser webcam capture
- MediaPipe hand landmark detection (when installed and supported)
- OpenCV/ORB experimental palm image matching
- SQLite user and simulated transaction records

## Run on Windows

1. Install **Python 3.11 (64-bit)**.
2. Extract the ZIP folder.
3. Double-click `run_windows.bat`.
4. Wait for dependencies to install.
5. Open http://127.0.0.1:5000 in Chrome or Edge.
6. Register a person using at least 3 clear palm images. For experiments, use 10–20 images captured at varied angles and lighting.
7. Enter a recipient and amount, click Scan palm to pay, allow camera access, then click Analyse palm.
8. If matched, review the name and transaction details, then confirm the simulated payment.

If `py -3.11` is not recognized, install Python 3.11 and enable "Add Python to PATH".

## Dataset guidance

- Capture the palm open, fingers naturally separated, palm facing the camera.
- Keep the full palm visible and use even lighting.
- Add samples from small variations in distance, angle and lighting.
- Do not mix different people's images in one registration.
- Keep a separate set of new images to test recognition quality.
- This starter uses an ORB descriptor matcher as a baseline, not a trained deep-learning biometric model. It may fail to distinguish people reliably and can produce false matches.
- MediaPipe is used for 21 hand landmarks and an approximate palm crop when available. The UI camera overlay is illustrative; it does not draw live landmark dots yet.

## Important limitations

**This is not a real payment application.** The payment endpoint only records a simulated transaction in the local SQLite database. It does not connect to UPI, a bank, or a payment gateway, and no money is transferred.

Do not use this experimental matcher to authorize real payments. A production biometric payment system needs robust biometric evaluation, presentation-attack/liveness detection, encryption and key management, consent and deletion controls, security testing, and integration through an appropriately authorised payment provider.

Biometric images are sensitive personal data. Use only your own images or images from people who have explicitly consented. Keep the project folder private. To reset local demo data, stop the app and delete `palmone.db` and the relevant folders under `dataset/`.

## Troubleshooting

- **Camera won't start:** use `http://127.0.0.1:5000` (not a network IP), allow camera access, and close other apps using the camera.
- **MediaPipe install issue:** confirm Python 3.11 64-bit, then run `pip install mediapipe==0.10.21`.
- **Palm not detected:** improve lighting, keep the palm fully visible, and move closer.
- **No identity match:** register more varied images; this prototype's matching is experimental and not guaranteed.
