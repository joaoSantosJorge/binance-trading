document.getElementById("year").textContent = new Date().getFullYear();

const form = document.getElementById("contactForm");
const status = document.getElementById("formStatus");

form.addEventListener("submit", (event) => {
  event.preventDefault();
  status.className = "form-status";
  status.textContent = "";

  const data = new FormData(form);
  const name = data.get("name")?.toString().trim();
  const email = data.get("email")?.toString().trim();
  const message = data.get("message")?.toString().trim();

  if (!name || !email || !message) {
    status.classList.add("error");
    status.textContent = "Please fill in your name, email, and a short message.";
    return;
  }

  const emailOk = /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email);
  if (!emailOk) {
    status.classList.add("error");
    status.textContent = "That email address doesn't look right.";
    return;
  }

  const subject = encodeURIComponent(`New project enquiry — ${name}`);
  const body = encodeURIComponent(
    `Name: ${name}\nEmail: ${email}\nCompany: ${data.get("company") || "-"}\n\n${message}`
  );
  window.location.href = `mailto:hello@crushingtuesdays.com?subject=${subject}&body=${body}`;

  status.classList.add("success");
  status.textContent = "Opening your email app… if nothing happens, write us at hello@crushingtuesdays.com.";
  form.reset();
});
