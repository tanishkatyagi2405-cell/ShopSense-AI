document.addEventListener("DOMContentLoaded", function () {
  document.querySelectorAll(".js-wishlist-btn").forEach(function (btn) {
    btn.addEventListener("click", function (e) {
      e.preventDefault();
      const url = btn.dataset.url;
      fetch(url, {
        method: "POST",
        headers: { "X-Requested-With": "XMLHttpRequest" },
      })
        .then((r) => r.json())
        .then((data) => {
          const icon = btn.querySelector("i");
          if (data.added) {
            icon.classList.remove("far");
            icon.classList.add("fas", "text-danger");
          } else {
            icon.classList.remove("fas", "text-danger");
            icon.classList.add("far");
          }
        })
        .catch(() => {});
    });
  });
});
