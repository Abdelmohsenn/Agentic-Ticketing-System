from src.app.mail.otp import send_otp_email

test_receiver = "m7mdcena77@gmail.com"
result = send_otp_email(test_receiver)
if result:
    print(f"OTP generated for {test_receiver}: {result}")
else:
    print("OTP sending failed — see error above.")
