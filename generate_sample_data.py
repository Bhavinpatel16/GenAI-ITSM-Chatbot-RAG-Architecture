# generate_sample_data.py – Generate realistic ITSM sample data for testing

import pandas as pd
import random
import os
from datetime import datetime, timedelta

ISSUES = [
    ("VPN Connectivity", "User cannot connect to corporate VPN. Check VPN client version, reinstall if outdated. Verify network adapter settings. Reset TCP/IP stack using: netsh int ip reset. Restart VPN service."),
    ("Laptop Overheating", "Clean air vents with compressed air. Update BIOS and thermal drivers. Use cooling pad. Check CPU usage in Task Manager — close background apps. Reapply thermal paste if issue persists."),
    ("Outlook Not Opening", "Launch in safe mode: outlook.exe /safe. Disable add-ins. Repair Office via Control Panel > Programs. Delete Outlook profile and recreate. Run ScanPST.exe to repair data file."),
    ("Cannot Access Shared Drive", "Verify network connectivity. Check drive mapping: net use. Confirm user has folder permissions via IT Admin. Reconnect drive: Map Network Drive in File Explorer. Flush DNS: ipconfig /flushdns."),
    ("Printer Not Working", "Restart Print Spooler service. Delete stuck print jobs. Reinstall printer driver. Check USB/network connection. Ensure printer is set as default in Settings > Printers."),
    ("Slow Computer Performance", "Run Disk Cleanup. Disable startup programs via Task Manager. Scan for malware. Upgrade RAM if below 8GB. Defragment HDD or optimize SSD. Clear temp files."),
    ("Password Reset", "Reset via Active Directory: ADUC console > User > Reset Password. Ensure account is unlocked. User must change password on next login. Verify MFA is configured correctly."),
    ("Software Installation Failed", "Run installer as Administrator. Check disk space (min 5GB free). Disable antivirus temporarily. Check Windows Installer service is running. Review event logs for error codes."),
    ("Blue Screen of Death", "Note error code. Boot in Safe Mode. Update or rollback recent drivers. Run sfc /scannow and DISM /Online /Cleanup-Image /RestoreHealth. Check RAM with MemTest86."),
    ("Email Not Sending", "Check SMTP settings. Verify internet connection. Clear Outbox. Rebuild Outlook profile. Check email size limits. Ensure antivirus is not blocking Outlook."),
    ("WiFi Disconnecting Frequently", "Update WiFi driver. Disable power saving on adapter. Change WiFi channel on router. Forget and reconnect to network. Run: netsh wlan delete profile name=* to clear saved profiles."),
    ("Microsoft Teams Audio Issues", "Check default audio device in Windows Sound settings. Update Teams. Clear Teams cache folder. Test microphone in Settings > Privacy > Microphone. Reinstall audio drivers."),
    ("Excel File Not Opening", "Check file is not corrupted. Repair Office installation. Disable hardware graphics acceleration. Try opening on another machine."),
    ("Two-Factor Authentication Issues", "Sync authenticator app time. Remove and re-add account in authenticator. Verify phone number on file. Use backup codes. Contact IT for account reset."),
    ("Remote Desktop Cannot Connect", "Ensure Remote Desktop is enabled on target PC. Check firewall port 3389 is open. Verify user is in Remote Desktop Users group. Use correct IP or hostname."),
    ("File Deleted by Mistake", "Check Recycle Bin. Restore from previous versions: right-click folder > Restore previous versions. Contact IT for backup restoration if not found."),
    ("Antivirus Alert", "Do not dismiss. Quarantine the file. Run full system scan. Report file path to security team. Reimport clean backup if system is compromised."),
    ("Browser Crashing", "Clear cache and cookies. Disable extensions. Update browser. Reset browser settings to default. Try incognito mode to identify extension conflicts."),
    ("Monitor Not Displaying", "Check cable connections. Try different port HDMI or DisplayPort. Update graphics driver. Detect display in Windows Display Settings. Test with different monitor."),
    ("Keyboard or Mouse Not Working", "Reconnect USB. Test on another port. Update HID drivers. Replace batteries for wireless devices. Check Device Manager for driver errors."),
    ("OneDrive Not Syncing", "Sign out and back in to OneDrive. Check available disk space. Pause and resume sync. Reset OneDrive: run %localappdata%\\Microsoft\\OneDrive\\onedrive.exe /reset. Reinstall if issue persists."),
    ("Microsoft Teams Video Not Working", "Check camera privacy settings in Windows. Update camera driver. Test camera in Camera app. Clear Teams cache. Reinstall Teams desktop client."),
    ("VPN Authentication Failed", "Verify username and password. Check MFA token is correct. Re-enroll MFA if expired. Contact IT to check RADIUS server. Try different VPN gateway server."),
    ("Account Locked Out", "Wait 15 minutes for auto-unlock. Contact IT helpdesk for immediate unlock via Active Directory. Verify correct password. Ensure Caps Lock is off. Reset password if needed."),
    ("SharePoint Access Denied", "Request access from site owner. Verify user is in correct security group. Clear browser cache and cookies. Try opening in different browser or incognito. Contact IT to check permissions."),
]

CATEGORIES = ["Hardware", "Software", "Network", "Access Management", "Email", "Security", "Peripheral", "Collaboration"]


def generate_sample_data(n: int = 500, output_path: str = "data/solutions.csv") -> None:
    os.makedirs("data", exist_ok=True)
    records    = []
    base_date  = datetime(2022, 1, 1)
    suffixes   = ["", " on Windows 10", " on Windows 11", " for remote users", " after update", " for laptop users", " intermittently"]

    for i in range(n):
        issue, solution = random.choice(ISSUES)
        records.append({
            "TICKET_ID":              f"TKT-{10000 + i}",
            "CREATED_DATE":           (base_date + timedelta(days=random.randint(0, 900))).strftime("%Y-%m-%d"),
            "CATEGORY":               random.choice(CATEGORIES),
            "ISSUE_TYPE":             issue + random.choice(suffixes),
            "SOLUTION_TEXT":          solution,
            "RESOLVED_BY":            f"Agent_{random.randint(1, 20):02d}",
            "RESOLUTION_TIME_HOURS":  round(random.uniform(0.5, 48), 1),
        })

    df = pd.DataFrame(records)
    df.to_csv(output_path, index=False)
    print(f"[SUCCESS] Generated {n} sample ITSM tickets → {output_path}")


if __name__ == "__main__":
    generate_sample_data(n=500)
